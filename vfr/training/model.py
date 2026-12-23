from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any, Mapping, Sequence

TARGET_LEAVES = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)
LANGUAGE_SCOPE = "model.language_model."
VISUAL_SCOPE = "model.visual"
PROJECTOR_MARKERS = (
    "model.visual.merger",
    "model.visual.deepstack_merger_list",
)


@dataclass(frozen=True)
class ParameterAudit:
    total_parameters: int
    trainable_parameters: int
    trainable_percentage: float
    matched_lora_modules: tuple[str, ...]
    matched_module_counts: dict[str, int]
    vision_trainable_parameters: int
    projector_trainable_parameters: int
    unexpected_trainable_parameters: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_repair_prompt_template(config: Mapping[str, Any]) -> str:
    prompt = config["prompt"]
    wrapper_id = str(prompt.get("wrapper_id", "pilot_v1"))
    key_by_wrapper = {
        "mining_v1": "mining_v1_template",
        "pilot_v1": "repair_template",
        "terse_v2": "terse_v2_template",
        "corrective_v1": "corrective_template",
    }
    if wrapper_id not in key_by_wrapper:
        raise ValueError(f"unsupported wrapper_id {wrapper_id!r}")
    key = key_by_wrapper[wrapper_id]
    if key not in prompt:
        raise ValueError(f"wrapper {wrapper_id!r} requires prompt.{key}")
    return str(prompt[key])


def resolve_repair_prompt_templates(config: Mapping[str, Any]) -> dict[str, str]:
    """Return every named binary repair wrapper from the resolved config."""

    prompt = config["prompt"]
    return {
        "mining_v1": str(prompt["mining_v1_template"]),
        "pilot_v1": str(prompt["repair_template"]),
        "terse_v2": str(prompt["terse_v2_template"]),
        "corrective_v1": str(prompt["corrective_template"]),
    }


def set_reproducible_seed(seed: int, *, deterministic_algorithms: bool) -> None:
    import torch

    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if deterministic_algorithms:
        torch.use_deterministic_algorithms(True)


def discover_lora_target_modules(model: Any) -> list[str]:
    import torch

    matches = []
    for name, module in model.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if name.startswith(LANGUAGE_SCOPE) and leaf in TARGET_LEAVES and isinstance(module, torch.nn.Linear):
            matches.append(name)
    return sorted(matches)


def load_processor(config: Mapping[str, Any]) -> Any:
    from transformers import AutoProcessor

    model_config = config["model"]
    processor = AutoProcessor.from_pretrained(
        model_config["model_id"],
        revision=model_config.get("revision"),
        local_files_only=bool(model_config.get("local_files_only", True)),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
    )
    processor.tokenizer.padding_side = "left"
    return processor


def load_base_model(
    config: Mapping[str, Any],
    *,
    device: str = "cuda",
) -> Any:
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one GPU via CUDA_VISIBLE_DEVICES")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to the model process")
    model_config = config["model"]
    if str(model_config.get("dtype")) != "bfloat16":
        raise RuntimeError("the fixed base precision must be bfloat16")
    if bool(model_config.get("qlora", False)):
        raise RuntimeError("QLoRA is disabled for this experiment")
    from transformers import AutoModelForImageTextToText as model_class

    model = model_class.from_pretrained(
        model_config["model_id"],
        revision=model_config.get("revision"),
        local_files_only=bool(model_config.get("local_files_only", True)),
        trust_remote_code=bool(model_config.get("trust_remote_code", False)),
        dtype=torch.bfloat16,
        attn_implementation=model_config.get("attention_implementation", "sdpa"),
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.config.use_cache = False
    return model


def create_lora_model(
    config: Mapping[str, Any],
    *,
    rank: int,
    alpha: int,
    dropout: float,
    adapter_path: str | Path | None = None,
    device: str = "cuda",
) -> tuple[Any, ParameterAudit]:
    from peft import LoraConfig, PeftModel, get_peft_model

    model = load_base_model(
        config,
        device=device,
    )
    intended = discover_lora_target_modules(model)
    expected = int(getattr(model.config.text_config, "num_hidden_layers", 0)) * len(TARGET_LEAVES)
    if not intended or len(intended) != expected:
        raise RuntimeError(f"unsafe LoRA module discovery: matched={len(intended)}, expected={expected}")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(False)

    if adapter_path is None:
        lora_config = LoraConfig(
            r=int(rank),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            bias="none",
            target_modules=intended,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
    else:
        model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True)

    model.config.use_cache = False
    if bool(config["model"].get("gradient_checkpointing", True)):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    audit = audit_trainable_parameters(model, intended)
    validate_parameter_audit(audit)
    return model, audit


def audit_trainable_parameters(model: Any, intended_modules: Sequence[str]) -> ParameterAudit:
    total = sum(int(parameter.numel()) for parameter in model.parameters())
    trainable = sum(int(parameter.numel()) for parameter in model.parameters() if parameter.requires_grad)
    vision_trainable = 0
    projector_trainable = 0
    unexpected = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        count = int(parameter.numel())
        normalized = _strip_peft_prefix(name)
        if VISUAL_SCOPE in normalized:
            vision_trainable += count
        if any(marker in normalized for marker in PROJECTOR_MARKERS):
            projector_trainable += count
        if "lora_A" not in name and "lora_B" not in name:
            unexpected.append(name)
    leaf_counts = Counter(name.rsplit(".", 1)[-1] for name in intended_modules)
    return ParameterAudit(
        total,
        trainable,
        100.0 * trainable / total if total else 0.0,
        tuple(intended_modules),
        dict(sorted(leaf_counts.items())),
        vision_trainable,
        projector_trainable,
        tuple(sorted(unexpected)),
    )


def validate_parameter_audit(audit: ParameterAudit) -> None:
    if not audit.matched_lora_modules:
        raise RuntimeError("no intended LoRA target modules were matched")
    if audit.vision_trainable_parameters:
        raise RuntimeError("vision parameters are unexpectedly trainable")
    if audit.projector_trainable_parameters:
        raise RuntimeError("visual connector/projector parameters are unexpectedly trainable")
    if audit.unexpected_trainable_parameters:
        raise RuntimeError(
            "unexpected non-LoRA trainable parameters: "
            + ", ".join(audit.unexpected_trainable_parameters[:10])
        )
    if audit.trainable_parameters <= 0:
        raise RuntimeError("LoRA injection produced no trainable parameters")


def _strip_peft_prefix(name: str) -> str:
    prefix = "base_model.model."
    if name.startswith(prefix):
        name = name[len(prefix) :]
    return name
