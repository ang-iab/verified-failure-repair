"""Small, offline checks against the archived implementation."""

import hashlib
import json
import unittest
from pathlib import Path

from vfr.io import ROOT, records
from vfr.fact_extraction.schema import UniversalFact
from vfr.pair_generation.generate_pairs import generate_pairs
from vfr.corrective_targets import CorrectiveRenderer
from vfr.training.per_example_ce import decision_weighted_shifted_causal_ce
from vfr.verification.committee import from_votes, normalize_answer, NormalizationError

HERE = Path(__file__).parent


class ExperimentTests(unittest.TestCase):
    def test_pairs(self):
        facts = [UniversalFact.from_dict(r) for r in records(HERE / "facts.jsonl")]
        pairs = generate_pairs(facts, ["object_existence", "negation_discourse"], seed=4)
        self.assertEqual(len(pairs), 12)
        payload = json.dumps([p.to_dict() for p in pairs], sort_keys=True).encode()
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "361a46a25eb746fc4830b9f2d5d16985a1807577a713a44b9a637ccc7e2dba59",
        )

    def test_targets(self):
        fixture = HERE / "target.json"
        renderer = CorrectiveRenderer(
            repo_root=ROOT,
            verified_path=fixture,
            template_path=ROOT / "prompts/corrective_templates.yaml",
            wrapper_path=ROOT / "prompts/instruction_wrappers.yaml",
        )
        result = renderer.render_pair(json.loads(fixture.read_text()))["training_targets"]
        self.assertEqual(result["q1"]["corrective"], "Yes, a drape appears white.")
        self.assertEqual(result["q2"]["corrective"], "No, a drape is white rather than purple.")
        self.assertEqual([result[k]["terse"] for k in ("q1", "q2")], ["Yes", "No"])

    def test_loss(self):
        import torch

        logits = torch.randn((3, 5, 9500), generator=torch.Generator().manual_seed(42), requires_grad=True)
        labels = torch.tensor(
            [[-100, -100, 9454, 67, 3], [-100, -100, -100, 2753, 53], [-100, -100, -100, -100, 9454]]
        )
        result = decision_weighted_shifted_causal_ce(logits, labels, decision_token_weight=2.0)
        expected = torch.tensor([8.16883659362793, 9.910150527954102, 7.469022274017334])
        torch.testing.assert_close(result.losses, expected, atol=2e-6, rtol=0)
        result.losses.mean().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())

    def test_votes(self):
        self.assertEqual(normalize_answer({"answer": " Yes "}).answer, "yes")
        with self.assertRaises(NormalizationError):
            normalize_answer("yes, probably")
        labels = {"q1": "Yes", "q2": "No"}
        for majority, decision in [
            ("yes", "keep_valid_failure"),
            ("no", "drop_type_b_label_error"),
            ("uncertain", "drop_ambiguous"),
            ("", "route_human_review"),
        ]:
            votes = {"a": [majority, "no"], "b": [majority, "no"], "c": ["yes", "uncertain"]}
            self.assertEqual(from_votes(votes, labels)["decision"], decision)


if __name__ == "__main__":
    unittest.main()
