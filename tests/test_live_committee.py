"""Offline tests. No request can leave the process."""

import importlib
import json
import os
import sys
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from vfr.io import ROOT, records
from vfr.verification import providers
from vfr.verification.committee import from_votes


with patch("sys.path", [str(ROOT / "scripts"), str(ROOT)] + sys.path):
    step = importlib.import_module("05_committee")


def reply(judge, answer):
    if judge == "claude":
        return {"stop_reason": "end_turn", "content": [{"type": "text", "text": answer}]}
    if judge == "gemini":
        return {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": answer}]}}]}
    return {"choices": [{"finish_reason": "stop", "message": {"content": answer}}]}


def calls():
    return [reply(j, a) for a in ("yes", "no") for j in providers.JUDGES]


class LiveCommitteeTests(unittest.TestCase):
    def setUp(self):
        self.post = self.enter_patch(patch.object(providers, "post"))
        self.sleep = self.enter_patch(patch.object(providers.time, "sleep"))
        self.enter_patch(patch("urllib.request.urlopen", side_effect=AssertionError("Network disabled")))
        variables = ("ANTHROPIC_API_KEY", "GOOGLE_API_KEY", "BYTEDANCE_API_KEY", "SEED_MODEL")
        self.enter_patch(patch.dict(os.environ, dict.fromkeys(variables, "offline")))
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.path = Path(work.name)
        (self.path / "image.jpg").write_bytes(b"fixture")
        self.args = Namespace(
            input=self.path / "input.jsonl",
            votes=self.path / "votes.jsonl",
            output=self.path / "verified.jsonl",
            image_root=self.path,
            quota=1,
            seed="example",
            resume=False,
        )

    def enter_patch(self, patcher):
        self.addCleanup(patcher.stop)
        return patcher.start()

    def prepare(self, kinds):
        rows = [
            dict(
                pair_id=str(i),
                failure_type=kind,
                image_path="image.jpg",
                questions={"q1": "Is there a dog?", "q2": "Is there a cat?"},
                stored_answers={"q1": "yes", "q2": "no"},
            )
            for i, kind in enumerate(kinds)
        ]
        self.args.input.write_text("".join(json.dumps(r) + "\n" for r in rows))
        # Include these fixtures in the first round in input order.
        self.enter_patch(patch.object(step, "records", return_value=rows))

    def ask(self, judge="claude"):
        return providers.ask(judge, "offline", {}, {})

    def test_429_and_transient_errors_use_backoff(self):
        self.post.side_effect = [
            HTTPError("offline", 429, "busy", {}, None),
            TimeoutError(),
            URLError("connection"),
            HTTPError("offline", 503, "busy", {}, None),
            reply("claude", " YES "),
        ]
        self.assertEqual(self.ask(), "yes")
        self.assertEqual(self.post.call_count, 5)
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [1, 2, 4, 8])

    def test_retry_bound_and_safe_diagnostic(self):
        self.post.side_effect = ConnectionError("sensitive transport detail")
        with self.assertRaisesRegex(providers.ProviderError, "^claude unavailable after 5 attempts$"):
            self.ask()
        self.assertEqual(self.post.call_count, 5)
        self.post.side_effect = HTTPError("offline", 403, "private detail", {"X-Test": "private"}, None)
        with self.assertRaisesRegex(providers.ProviderError, r"^claude rejected the request \(HTTP 403\)$"):
            self.ask()
        self.assertEqual(self.post.call_count, 6)

    def test_malformed_retries_once_and_continues(self):
        self.prepare(["a", "a"])
        self.post.side_effect = [
            json.JSONDecodeError("bad reply", "", 0),
            reply("claude", "yes, maybe"),
            *calls()[1:],
            *calls(),
        ]
        step.live(self.args)
        bad, good = records(self.args.votes)
        self.assertEqual(bad["votes"]["claude"], ["", "no"])
        result = from_votes(bad["votes"], {"q1": "yes", "q2": "no"})
        self.assertEqual(result["decision"], "route_human_review")
        self.assertEqual([r["pair_id"] for r in records(self.args.output)], [good["pair_id"]])
        self.assertEqual(self.post.call_count, 13)

    def test_malformed_recovery_refusals_and_truncation(self):
        self.post.side_effect = [{}, reply("gemini", "uncertain")]
        self.assertEqual(self.ask("gemini"), "uncertain")
        self.post.side_effect = [
            {"stop_reason": "refusal"},
            {"promptFeedback": {"blockReason": "SAFETY"}},
            {"choices": [{"finish_reason": "content_filter"}]},
            dict(reply("claude", "No"), stop_reason="max_tokens"),
            dict(reply("claude", "N"), stop_reason="max_tokens"),
        ]
        for judge in providers.JUDGES:
            self.assertEqual(self.ask(judge), "")
        self.assertEqual(self.ask(), "no")
        self.assertEqual(self.ask(), "")
        self.assertEqual(self.post.call_count, 7)

    def test_resume_recovers_counts_and_skips_already_sent_cells(self):
        self.prepare(["a", "a", "b", "b"])
        # First pair finished. The second 'a' is over quota. Interrupt midway
        # through the first 'b' after one answer and one uncertain delivery.
        self.post.side_effect = [*calls(), *calls()[:1], KeyboardInterrupt()]
        with self.assertRaises(KeyboardInterrupt):
            step.live(self.args)
        self.assertEqual(len(list(records(self.args.votes))), 1)
        self.args.output.write_text("partial")
        self.args.resume = True
        self.post.side_effect = [*calls()[2:], *calls()]
        step.live(self.args)
        self.assertEqual(self.post.call_count, 18)
        rows = list(records(self.args.votes))
        self.assertEqual([r["pair_id"] for r in rows], ["0", "2", "3"])
        self.assertEqual(rows[1]["votes"]["gemini"][0], "")
        self.assertEqual([r["pair_id"] for r in records(self.args.output)], ["0", "3"])
        expected = self.args.output.read_bytes()
        self.args.output.unlink()
        step.live(self.args)
        self.assertEqual(self.post.call_count, 18)
        self.assertEqual(self.args.output.read_bytes(), expected)

    def test_torn_append_is_recovered_without_another_call(self):
        self.prepare(["a"])
        self.post.side_effect = calls()

        def interrupt(log, values):
            log.stream.write(b'{"pair_id": "0", "vot')
            raise KeyboardInterrupt

        with patch.object(step.VoteLog, "commit", interrupt), self.assertRaises(KeyboardInterrupt):
            step.live(self.args)
        self.args.resume = True
        step.live(self.args)
        self.assertEqual(self.post.call_count, 6)
        self.assertEqual(len(list(records(self.args.votes))), 1)
        self.assertEqual(len(list(records(self.args.output))), 1)


if __name__ == "__main__":
    unittest.main()
