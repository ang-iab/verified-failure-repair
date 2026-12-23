"""Two phases so the extractor and generator never import incompatible Transformers."""

from argparse import ArgumentParser
from pathlib import Path
from vfr.io import records, model_args, settings, emit


def run(describe=False):
    p = ArgumentParser()
    model_args(p)
    p.add_argument("action", choices=["generate", "extract"])
    if describe:
        p.set_defaults(benchmark="VisMin")
    else:
        p.add_argument(
            "--benchmark",
            required=True,
            choices=[
                "heldout",
                "BLINK",
                "MME",
                "MMVP",
                "CV-Bench-2D",
                "CV-Bench-3D",
                "VisMin",
                "NegVQA",
                "AMBER",
                "MMBench",
                "NaturalBench",
                "HallusionBench",
                "RePOPE",
                "WhatsUp",
            ],
        )
    p.add_argument("--sources", type=Path, default=Path("sources"))
    p.add_argument("--adapter")
    p.add_argument("--muse", help="Optional local Muse snapshot")
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if a.action == "generate":
        from .generate import generate

        if a.benchmark == "AMBER":
            import json

            a.output.parent.mkdir(parents=True, exist_ok=True)
            with a.output.open("x") as dst:
                json.dump(list(generate(a, settings(a), describe)), dst)
        else:
            emit(a.output, generate(a, settings(a), describe))
    else:
        if not a.input:
            p.error("Specify --input with the generated JSONL")
        if a.benchmark in ("AMBER", "MMBench", "NaturalBench", "HallusionBench", "RePOPE"):
            p.error("Development benchmarks use the native labels from generate")
        from .extraction import extract

        emit(a.output, extract(list(records(a.input)), a.muse, uniform=describe))
