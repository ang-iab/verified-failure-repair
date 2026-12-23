"""Relation-only VisMin image task with the describe-first instruction."""

from _common import ROOT
from vfr.benchmarks.cli import run

if __name__ == "__main__":
    run(describe=True)
