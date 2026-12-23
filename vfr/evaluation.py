"""First-token scoring for the image conditions in the two papers."""

import hashlib
import numpy as np
from pathlib import Path
from PIL import Image

from .io import ROOT, records
from .failure_mining.binary_answer_scorer import BinaryAnswerScorer
from .training.model import load_base_model, load_processor


def load(config, adapter=None):
    processor = load_processor(config)
    model = load_base_model(config)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), processor


def image_file(source, image):
    if source == "gqa_train_balanced":
        return Path("data/GQA_train_images_balanced") / f"{image}.jpg"
    return Path("data/COCOtrain2017") / f"{int(image):012d}.jpg"


def items(dataset, root):
    for r in records(ROOT / "tables/data/items.csv.gz"):
        if r["dataset"] == dataset:
            yield r, root / image_file(r["source"], r["image"])


def score(config, args):
    import torch

    model, processor = load(config, args.adapter)
    template = config["prompt"]["terse_v2_template"]
    scorer = BinaryAnswerScorer(model, processor, prompt_template=template, validate_finite_tensors=True)
    if args.dataset == "WhatsUp":
        from .benchmarks.whatsup import binary

        tasks = binary(args.sources / "WhatsUp", args.condition)
    else:
        tasks = items(args.dataset, args.image_root)
    with torch.inference_mode():
        for idx, (row, path) in enumerate(tasks):
            if args.pairs and idx >= 2 * args.pairs:
                break
            if "sha256" in row and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
                raise ValueError(f"Image hash mismatch for {path}")
            if args.condition in ("real", "restated"):
                result = scorer.score_binary_answers(path, row["question"])
            else:
                with Image.open(path) as image:
                    if args.condition == "noisy":
                        altered = build_image_triplet(
                            image.convert("RGB"), base_seed=20260815, pair_id=row["pair"], cell_id=row["cell"]
                        )[0]["noisy"]
                    else:
                        altered = Image.new("RGB", image.size)
                result = scorer.score_binary_answers_image(altered, row["question"])
            if result.scoring_status not in {"ok", "tie"}:
                raise RuntimeError(result.scoring_status)
            predicted = result.predicted_answer.title() if result.predicted_answer else None
            yield dict(
                dataset=args.dataset,
                pair=row["pair"],
                cell=row["cell"],
                condition=args.condition,
                log_yes=result.yes_logprob,
                log_no=result.no_logprob,
                answer=predicted,
                correct=int(predicted == row["label"]),
            )


def noise_seed(base_seed: int, pair_id: str, cell_id: str) -> int:
    value = f"{base_seed}|{pair_id}|{cell_id}|uniform-rgb-v1".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:16], "big")


def build_image_triplet(
    real: Image.Image, *, base_seed: int, pair_id: str, cell_id: str
) -> tuple[dict[str, Image.Image], int]:
    if real.mode != "RGB":
        raise ValueError("source image must be converted to RGB before ablation")
    width, height = real.size
    seed = noise_seed(base_seed, pair_id, cell_id)
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    images = {
        "real": real,
        "zeroed": Image.new("RGB", (width, height), (0, 0, 0)),
        "noisy": Image.fromarray(noise, mode="RGB"),
    }
    if {image.size for image in images.values()} != {(width, height)}:
        raise AssertionError("ablated source dimensions differ")
    return images, seed
