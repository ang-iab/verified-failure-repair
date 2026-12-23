"""Score both questions and retain failures of either cell."""

from argparse import ArgumentParser
from pathlib import Path
from _common import ROOT
from vfr.evaluation import load, BinaryAnswerScorer
from vfr.io import model_args, settings, records, emit


def resolved(target):
    return all(target[slot]["scoring_status"] == "ok" for slot in ("q1", "q2"))


def mine(a, config):
    import torch

    model, processor = load(config)
    scorer = BinaryAnswerScorer(
        model, processor, prompt_template=config["prompt"]["mining_v1_template"], validate_finite_tensors=True
    )
    with torch.inference_mode():
        for r in records(a.input):
            target = dict(
                model_id=config["model"]["model_id"],
                model_revision=config["model"]["revision"],
                inference_method="binary_answer_logprob",
                prompt_version="mining_v1",
            )
            for slot in ("q1", "q2"):
                score = scorer.score_binary_answers(a.image_root / r["image_path"], r[slot])
                if score.scoring_status not in ("ok", "tie"):
                    raise ValueError(score.scoring_status)
                answer = r["a" + slot[1]].lower()
                target[slot] = dict(
                    score.to_dict(), correct=score.predicted_answer == answer, gold_answer=answer
                )
            # A tie left the entire pair unresolved in the mining run.
            if not resolved(target):
                continue
            target["pair_correct"] = target["q1"]["correct"] and target["q2"]["correct"]
            target["pair_failed"] = not target["pair_correct"]
            if target["pair_failed"]:
                row = {
                    k: r[k] for k in ("pair_id", "image_id", "image_path", "source_dataset", "failure_type")
                }
                yield dict(
                    row,
                    source_candidate=r,
                    target_failure=target,
                    questions={k: r[k] for k in ("q1", "q2")},
                    stored_answers={"q1": r["a1"], "q2": r["a2"]},
                )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--input", type=Path, default=Path("work/candidates.jsonl"))
    p.add_argument("--output", type=Path, default=Path("work/failures.jsonl"))
    args = p.parse_args()
    emit(args.output, mine(args, settings(args)))
