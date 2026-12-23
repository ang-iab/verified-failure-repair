"""Train one LoRA adapter with the published update schedule."""

from argparse import ArgumentParser
from _common import ROOT
from vfr.io import model_args, settings, records
from vfr.training.trainer import train

if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    model_args(p)
    p.add_argument("--repair")
    p.add_argument("--replay")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, help="Stop early without shortening the LR schedule")
    a = p.parse_args()
    config = settings(a)
    data = config["data"]
    pairs = list(records(a.repair or ROOT / data["repair"])) if data["repair"] else []
    replay = list(records(a.replay or ROOT / data["replay"])) if data["replay"] else []
    if any(r.get("split", "train") != "train" for r in pairs):
        p.error("Repair input must be TRAIN")
    if any(r.get("replay_split", "train") != "train" for r in replay):
        p.error("Replay input must be TRAIN")
    train(config, pairs, replay, a.image_root, a.output, a.steps)
