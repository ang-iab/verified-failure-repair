"""Resolve and validate the slots, then render both styles with the final grammar."""

from argparse import ArgumentParser
from pathlib import Path
from _common import ROOT
from vfr.io import records
from vfr.corrective_targets import CorrectiveRenderer, SourcePaths, build_resolved_slots
from vfr.repair.serialization import write_jsonl


def main(a):
    w = a.work.resolve()
    sources = SourcePaths(
        w / "verified.jsonl",
        w / "candidates.jsonl",
        w / "gqa.jsonl",
        w / "relations.jsonl",
        w / "counts.jsonl",
    )
    result = build_resolved_slots(
        repo_root=a.root.resolve(), sources=sources, output_path=w / "resolved.jsonl"
    )
    print(result)
    if result["unresolved"]:
        raise ValueError("Inspect unresolved.jsonl before freezing")
    renderer = CorrectiveRenderer(
        repo_root=a.root.resolve(),
        verified_path=sources.verified_failures,
        count_words_path=a.prompts / "count_words.yaml",
        count_plurals_path=a.prompts / "count_plurals.yaml",
        template_path=ROOT / "prompts/corrective_templates.yaml",
        wrapper_path=ROOT / "prompts/instruction_wrappers.yaml",
    )
    write_jsonl(w / "targets.jsonl", (renderer.render_pair(r) for r in records(w / "resolved.jsonl")))


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--prompts", type=Path, default=ROOT / "prompts")
    main(p.parse_args())
