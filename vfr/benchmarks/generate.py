"""Run the pinned VLMEvalKit Qwen3-VL backend with the study's greedy settings."""

import os
from vfr.evaluation import load
from vfr.io import ROOT, records
from .whatsup import images, mcq, CONFIG
from .relation import intervene


def backend(model, processor, cap):
    from vlmeval.vlm.qwen3_vl.model import Qwen3VLChat
    from vlmeval.vlm.qwen3_vl.prompt import Qwen3VLPromptMixin

    # Keep the pinned backend's preprocessing and generate_inner_transformers.
    # The loader above already attached the requested PEFT adapter.
    worker = Qwen3VLChat.__new__(Qwen3VLChat)
    Qwen3VLPromptMixin.__init__(worker, use_custom_prompt=False)
    worker.model, worker.processor = model, processor
    worker.model_path = str(model.config.name_or_path)
    worker.min_pixels = worker.max_pixels = worker.total_pixels = None
    worker.system_prompt = None
    worker.post_process = worker.use_audio_in_video = worker.verbose = False
    worker.use_vllm = worker.use_lmdeploy = False
    worker.max_new_tokens = cap
    worker.repetition_penalty = 1.0
    worker.presence_penalty = 0.0
    worker.generate_kwargs = dict(max_new_tokens=cap, repetition_penalty=1.0, do_sample=False)
    model.generation_config.do_sample = False
    model.generation_config.temperature = model.generation_config.top_p = model.generation_config.top_k = None
    return worker


def messages(paths, prompt):
    return [dict(type="image", value=str(p)) for p in paths] + [dict(type="text", value=prompt)]


def respond(model, processor, paths, prompt, cap):
    import torch

    with torch.inference_mode():
        return backend(model, processor, cap).generate(messages(paths, prompt), dataset=None)


def selected(name):
    # Use the exact retained IDs so that excluded images cannot re-enter a run.
    file = (
        "capability"
        if name in ("VisMin", "NegVQA")
        else "development"
        if name in ("NaturalBench", "MMBench", "HallusionBench", "RePOPE")
        else "heldout"
    )
    return {r["item"] for r in records(ROOT / f"tables/data/{file}.csv.gz") if r["benchmark"] == name}


def toolkit(name, folder):
    import pandas as pd
    from vlmeval.dataset.image_yorn import ImageYORNDataset
    from vlmeval.dataset.image_mcq import ImageMCQDataset, CVBench, NaturalBenchDataset
    from vlmeval.dataset.utils.multiple_choice import build_choices

    native = {"MMBench": "MMBench_DEV_EN_V11", "NaturalBench": "NaturalBenchDataset"}.get(name, name)
    cls = {"MME": ImageYORNDataset, "NaturalBench": NaturalBenchDataset}.get(name, ImageMCQDataset)
    if name.startswith("CV-Bench"):
        cls = CVBench
    if not (folder / "vlmeval" / (native + ".tsv")).is_file():
        raise FileNotFoundError(f"Download {native} with step 01")
    ds = cls(dataset=native)
    wanted = selected(name)
    remaining = wanted.copy()
    for _, row in ds.data.iterrows():
        key = str(row["index"])
        unit = str(int(key) % 1_000_000) if name == "MMBench" else key
        if unit not in wanted:
            continue
        remaining.discard(unit)
        if name == "MME":
            options = {"Yes": "Yes", "No": "No"}
        elif name == "NaturalBench":
            options = {"Yes": "Yes", "No": "No"} if row["type"] == "yes_no" else {"A": "A", "B": "B"}
        else:
            options = {k: str(v) for k, v in build_choices(row).items() if not pd.isna(v)}
        label = str(row["answer"])
        yield name + ":" + key, ds.build_prompt(row), str(row["question"]), options, label, native
    if remaining:
        raise ValueError(f"Missing {len(remaining)} retained {name} items")


def unpack(image, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        dest.write_bytes(image["bytes"])
    return str(dest.resolve())


def capability(name, folder, describe=False):
    import pyarrow as pa
    import pyarrow.parquet as pq

    wanted = selected(name)
    dest = folder / name / "images"
    if name == "NegVQA":
        import pandas as pd
        from vlmeval.dataset.image_mcq import CustomMCQDataset

        ds = CustomMCQDataset.__new__(CustomMCQDataset)
        ds.meta_only = True
        for path in (folder / name).glob("*.parquet"):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=32):
                for row in batch.to_pylist():
                    for variant in ("original", "negated"):
                        key = f"NegVQA/dev/{row['index']}/{variant}"
                        if key not in wanted:
                            continue
                        wanted.remove(key)
                        image = unpack(row["image"], dest / f"{row['index']}.jpg")
                        question = row[variant + "_question"]
                        opts = {k: row[k] for k in ("A", "B")}
                        line = pd.Series(dict(opts, question=question, image_path=[image]))
                        yield key, ds.build_prompt(line), question, opts, row[variant + "_answer"], name
    else:
        # Use the published question columns, including their exact choice strings.
        for path in sorted((folder / name).glob("*.arrow")):
            for batch in pa.ipc.open_stream(str(path)):
                for row in batch.to_pylist():
                    group = f"VisMin/{row['category']}/{row['id']}"
                    if not any(group + f"/image{i}" in wanted for i in (0, 1)):
                        continue
                    photos = [unpack(row[f"image_{i}"], dest / group / f"{i}.jpg") for i in (0, 1)]
                    for i in (0, 1):
                        for task in ("text", "image"):
                            key = group + f"/{task}{i}"
                            if key not in wanted:
                                continue
                            wanted.remove(key)
                            if task == "image":
                                opts = {"First": "the first image", "Second": "the second image"}
                                paths = photos
                                prefix = "<image_0> <image_1> "
                            else:
                                opts = {"A": row["text_0"], "B": row["text_1"]}
                                paths = [photos[i]]
                                prefix = f"<image_{i}> "
                            question = row[f"{task}_question_{i}"].removeprefix(prefix)
                            msg = messages(paths, question)
                            label = list(opts)[i]
                            if describe:
                                if row["category"] != "relation" or task != "image":
                                    continue
                                msg = intervene(dict(task=task, label=label, messages=msg), "reasoning")[
                                    "messages"
                                ]
                                question = msg[-1]["value"]
                            yield key, msg, question, opts, label, None
    if wanted:
        raise ValueError(f"Missing {len(wanted)} retained {name} requests")


def choice(folder):
    for key, path, captions in images(folder / "WhatsUp"):
        for rotation in range(4):
            opts, text, label = mcq(captions, rotation)
            yield (
                f"WhatsUp/{key}/rotation{rotation}",
                messages([path], text),
                CONFIG["whatsup_question"],
                opts,
                label,
                None,
            )


def generate(a, cfg, describe):
    import torch

    torch.manual_seed(42)
    name = a.benchmark
    os.environ["LMUData"] = str((a.sources / "vlmeval").resolve())
    model, processor = load(cfg, a.adapter)
    # The five held-out benchmarks shared one sample of literal responses per adapter.
    names = ("MME", "CV-Bench-2D", "CV-Bench-3D", "MMVP", "BLINK") if name == "heldout" else (name,)
    for benchmark in names:
        yield from generate_set(benchmark, a.sources, model, processor, describe)


def generate_set(name, sources, model, processor, describe):
    import torch

    if name == "AMBER":
        from .development import amber_tasks, generate_batch
        from .binary import extract_yes_no

        worker = backend(model, processor, 256)
        for r in amber_tasks(sources / name):
            raw = generate_batch(worker, [r], max_new_tokens=256 if r["generative"] else 32)[0]
            yield dict(id=r["id"], response=raw if r["generative"] else extract_yes_no(raw))
        return
    if name in ("RePOPE", "HallusionBench"):
        from .development import binary_tasks, generate_batch
        from .binary import score_yes_no_exact

        worker = backend(model, processor, 32)
        for r in binary_tasks(name, sources, selected(name)):
            output = generate_batch(worker, [r], max_new_tokens=32)[0]
            label, hit = score_yes_no_exact(output, r["answer"])
            yield dict(request_id=r["sample_id"], response=output, label=label, correct=hit)
        return
    worker = backend(model, processor, 512 if name == "VisMin" else 4096)
    if name == "WhatsUp":
        tasks = choice(sources)
    elif name in ("NegVQA", "VisMin"):
        tasks = capability(name, sources, describe)
    else:
        tasks = toolkit(name, sources)
    with torch.inference_mode():
        for key, msg, question, options, label, native in tasks:
            output = worker.generate(msg, dataset=native)
            # NegVQA selects the shared generic choice template. The model never sees this key.
            row = dict(
                request_id=key,
                dataset=name,
                benchmark="VisMin" if name == "VisMin" else "NegVQA",
                question=question,
                options=options,
                response=output,
                gold=label,
            )
            if name == "NaturalBench":
                from vlmeval.dataset.utils.naturalbench import extract_answer

                row["label"] = extract_answer(output, "yes_no" if "Yes" in options else "multiple_choice")
                row["correct"] = row["label"] == int(label in ("Yes", "A"))
            if name == "MMBench":
                from vlmeval.dataset.utils.multiple_choice import extract_answer_from_item
                import pandas as pd

                sample = pd.Series(
                    dict(options, question=question, prediction=output, answer=label, index=key)
                )
                row["label"] = extract_answer_from_item(None, sample, dataset_name=native)["opt"]
                row["unit"] = int(key.split(":")[-1]) % 1_000_000
                row["correct"] = row["label"] == label
            yield row
