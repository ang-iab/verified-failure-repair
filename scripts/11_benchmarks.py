"""Generate benchmark responses, extract commitments or replay search decisions."""

import sys
from _common import ROOT
from vfr.benchmarks.cli import run

if __name__ == "__main__":
    if sys.argv[1:] == ["select"]:
        from vfr.benchmarks.search import selections

        selections()
    else:
        run()
