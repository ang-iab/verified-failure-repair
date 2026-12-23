"""VFR and control runs. Keep the original pair and replay reduction order."""

import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .pair_sampler import TypeBalancedPairSampler, ShuffledRecordSampler, batches, epoch_plan
from .model import (
    create_lora_model,
    load_processor,
    resolve_repair_prompt_template,
    resolve_repair_prompt_templates,
    set_reproducible_seed,
)


def _modality_batches(records: Sequence[Mapping[str, Any]], size: int) -> list[Sequence[Mapping[str, Any]]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {
        "image_text": [],
        "text_only": [],
        "multi_image_text": [],
    }
    for record in records:
        modality = str(record.get("modality"))
        if modality not in grouped:
            raise ValueError(f"unexpected replay modality: {modality}")
        grouped[modality].append(record)
    result: list[Sequence[Mapping[str, Any]]] = []
    for modality in ("image_text", "text_only", "multi_image_text"):
        values = grouped[modality]
        chunk_size = 1 if modality == "multi_image_text" else size
        result.extend(values[start : start + chunk_size] for start in range(0, len(values), chunk_size))
    return result


def updates(config, pairs, replay):
    seed = config["seed"]
    obj = config["objective"]
    runtime = config["runtime"]
    budget = config["optimization"]["update_budget"]
    if "ratio_epoch" in config:
        n = config["ratio_epoch"]["replay_prefix_length"]
        replay = sorted(replay, key=lambda r: r["replay_rank"])[:n]
        if len(replay) != n or len(pairs) != 12000:
            raise ValueError("Replay sweep requires the full requested prefix and all TRAIN pairs")
        plan = epoch_plan(n)
    else:
        allocation = dict(
            repair_pairs=obj["repair_pairs_per_update"],
            replay_examples=obj["replay_examples_per_update"],
            repair_weight=obj["repair_weight"],
            replay_weight=obj["replay_weight"],
        )
        plan = [allocation] * budget
    if len(plan) != budget:
        raise ValueError("Schedule length differs from update budget")
    repair_sampler = (
        TypeBalancedPairSampler(pairs, seed=seed, failure_types=config["data"]["allowed_failure_types"])
        if pairs
        else None
    )
    replay_sampler = ShuffledRecordSampler(replay, seed=seed + 10_000) if replay else None
    for row in plan:
        m, n = row["repair_pairs"], row["replay_examples"]
        chunks = []
        if m:
            for chunk in batches(repair_sampler.sample(m), runtime["repair_pair_microbatch_size"]):
                chunks.append(("repair", chunk, row["repair_weight"] * len(chunk) / m))
        if n:
            selected = replay_sampler.sample(n)
            for chunk in _modality_batches(selected, runtime["replay_microbatch_size"]):
                chunks.append(("replay", chunk, row["replay_weight"] * len(chunk) / n))
        yield chunks


def train(config, pairs, replay, repo_root, output, steps):
    import torch
    from transformers import TrainingArguments, get_cosine_schedule_with_warmup
    from .pair_collator import Qwen3VLPairCollator
    from .pair_replay_trainer import PairReplayTrainer
    from .vismin_baseline import VisMinNativeCollator, VisMinNativeTrainer

    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=False)
    opt = config["optimization"]
    budget = opt["update_budget"]
    if steps is not None and not 0 < steps <= budget:
        raise ValueError("Invalid stop step")
    set_reproducible_seed(config["seed"], deterministic_algorithms=False)
    processor = load_processor(config)
    model, _ = create_lora_model(config, **config["lora"])
    native = config["arm"].startswith("VisMin-native")
    collator_type = VisMinNativeCollator if native else Qwen3VLPairCollator
    trainer_type = VisMinNativeTrainer if native else PairReplayTrainer
    collator = collator_type(
        processor,
        repo_root=repo_root,
        repair_prompt_template=resolve_repair_prompt_template(config),
        max_sequence_tokens=int(config["runtime"]["max_text_tokens"]),
        target_style=str(config["prompt"].get("target_style", "terse")),
        supervise_turn_end=bool(config["prompt"].get("supervise_turn_end", False)),
        pair_assignment_field=config["prompt"].get("pair_assignment_field"),
        repair_prompt_templates=resolve_repair_prompt_templates(config),
    )
    loss_trainer = trainer_type(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / ".trainer_runtime"),
            per_device_train_batch_size=1,
            bf16=True,
            remove_unused_columns=False,
            report_to=[],
            disable_tqdm=True,
        ),
        processing_class=processor,
        decision_token_weight=float(config["objective"].get("decision_token_weight", 1.0)),
    )
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=opt["learning_rate"],
        betas=(
            float(config["optimization"]["adam_beta1"]),
            float(config["optimization"]["adam_beta2"]),
        ),
        eps=float(config["optimization"]["adam_epsilon"]),
        weight_decay=float(config["optimization"]["weight_decay"]),
    )
    warmup_steps = int(math.ceil(budget * float(config["optimization"]["warmup_ratio"])))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=budget,
    )

    model.train()
    collate = {
        "repair": collator.collate_units if native else collator.collate_pairs,
        "replay": collator.collate_replay,
    }
    for update, chunks in enumerate(updates(config, pairs, replay), 1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for kind, chunk, scale in chunks:
            batch = collate[kind](chunk).to("cuda")
            loss = loss_trainer.compute_loss(model, {"sample_kind": kind, "batch": batch})
            (loss * scale).backward()
            total += loss.detach().item() * scale
            del batch, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, float(config["optimization"]["max_grad_norm"])
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient norm at optimizer update {update}")
        optimizer.step()
        scheduler.step()
        print(f"step={update} loss={total:.9f} gradient_norm={grad_norm:.6f}", flush=True)
        if update == steps:
            break
    model.save_pretrained(output_dir / "adapter")
