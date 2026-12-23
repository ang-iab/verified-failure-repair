"""Generate the subject, attribute, relation, negation and caption-count shards."""

from argparse import ArgumentParser
from itertools import chain
from pathlib import Path
from _common import ROOT
from vfr.io import records, emit
from vfr.fact_extraction.schema import UniversalFact
from vfr.pair_generation.generate_pairs import generate_pairs
from vfr.pair_generation.coco_instance_counts import load_coco_instance_count_index


def generate(a):
    excluded = {r["pair_id"] for path in a.exclude for r in records(path)}
    # The first pool predates uncapped scene graphs. Preserve its selected pairs
    # and exclude their IDs when generating the larger second pool.
    for r in records(ROOT / "data/train/round-one.jsonl.gz"):
        excluded.add(r["pair_id"])
        yield r
    for sources, kinds, types in [
        (["gqa", "relations"], {"object_existence"}, ["object_existence", "negation_discourse"]),
        (["gqa"], {"object_existence", "attribute"}, ["attribute_swap"]),
        (["relations"], None, ["spatial_relation"]),
        (["counts"], {"count"}, ["counting_comparison"]),
    ]:
        stream = chain.from_iterable(records(a.work / (s + ".jsonl")) for s in sources)
        facts = [UniversalFact.from_dict(r) for r in stream if kinds is None or r["fact_type"] in kinds]
        kwargs = dict(default_source_role="general_visual_facts")
        if types == ["counting_comparison"]:
            index = load_coco_instance_count_index(a.instances)
            kwargs.update(
                coco_instance_counts=index.counts_by_image,
                coco_categories=index.categories,
                coco_instance_verifier=a.instances.name,
                default_source_role="coco_caption_count_facts",
            )
        pairs = generate_pairs(
            facts,
            types,
            seed=a.seed,
            excluded_pair_ids=excluded,
            balance_by_type=len(types) == 2,
            variants_per_fact={t: {"attribute_swap": 9, "counting_comparison": 10}.get(t, 1) for t in types},
            target_counts={t: a.quota for t in types},
            **kwargs,
        )
        del facts
        for t in types:
            n = sum(p.failure_type == t for p in pairs)
            print(t, n, "requested", a.quota)
        for pair in pairs:
            yield pair.to_dict()


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument(
        "--instances", type=Path, default=Path("data/COCO2017_annotations/instances_train2017.json")
    )
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--exclude", type=Path, action="append", default=[])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quota", type=int, default=500000)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    emit(args.output or args.work / "candidates.jsonl", generate(args))
