"""Check the official and robust MMBench tiers against the saved seed scores."""

from contextlib import redirect_stdout
import io
import json
import unittest

from vfr.benchmarks.search import adoption_threshold, selections
from vfr.io import ROOT


class SearchTests(unittest.TestCase):
    def test_registered_adoption_thresholds(self):
        cfg = json.loads((ROOT / "configs/search/development.json").read_text())
        spreads = cfg["VFR"]["spreads"]
        # Robust full-view circular hits for VFR seeds 42, 43 and 44.
        scores = [100 * hit / 1292 for hit in (1102, 1102, 1099)]
        self.assertEqual(spreads["mmbench_robust"], max(scores) - min(scores))
        output = io.StringIO()
        with redirect_stdout(output):
            selections()
        for arm in ("VFR", "VisMin-controlled", "VisMin-native"):
            expected = 0.8375878458541486 if arm == "VisMin-native" else 0.8182380006529115
            actual = adoption_threshold(spreads, cfg[arm]["adoption_mmbench"])
            self.assertAlmostEqual(actual, expected, places=12)
            lines = [s for s in output.getvalue().splitlines() if s.startswith(arm + " ") and "gain" in s]
            self.assertEqual(len(lines), 1)
            self.assertIn(f"threshold {expected:.6f} pp keep reference", lines[0])
