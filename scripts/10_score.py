"""Evaluate released binary items in the published order."""

from argparse import ArgumentParser
from pathlib import Path
from _common import ROOT
from vfr.io import model_args, settings, emit
from vfr.evaluation import score

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument(
        "--dataset",
        choices=[
            "VAL",
            "TEST",
            "gold",
            "rephrased",
            "P",
            "C",
            "WhatsUp",
            "vismin-controlled",
            "vismin-native",
        ],
        required=True,
    )
    p.add_argument(
        "--condition", choices=["real", "zeroed", "noisy", "text", "restated", "black"], default="real"
    )
    p.add_argument("--sources", type=Path, default=Path("sources"))
    p.add_argument("--adapter", help="Omit for the base model")
    p.add_argument("--pairs", type=int)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    if args.condition in ("restated", "black") and args.dataset != "WhatsUp":
        p.error("Restated and black are What’sUp conditions")
    if args.dataset.startswith("vismin-"):
        from vfr.benchmarks.validation import score_validation

        path = ROOT / "work" / (args.dataset + "-validation.jsonl.gz")
        emit(args.output, score_validation(settings(args), args.adapter, path))
    elif args.condition == "text":
        if args.dataset == "WhatsUp":
            p.error("No text-only classifier for What’sUp")
        from vfr.question_only import predict

        emit(args.output, predict(args.dataset))
    else:
        emit(args.output, score(settings(args), args))
