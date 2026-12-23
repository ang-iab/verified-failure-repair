"""Build the three fact streams used for the uncapped candidate pool."""

from argparse import ArgumentParser
import json
from pathlib import Path

from _common import ROOT
from vfr.annotation_converters.scene_graphs import convert_scene_graphs
from vfr.annotation_converters.clean_captions import clean_coco_captions
from vfr.annotation_converters.coco_captions_to_universal import convert_coco_records
from vfr.annotation_converters.coco_instances_to_universal import convert_coco_instances_and_captions
from vfr.annotation_converters.gqa_captions_to_universal import convert_gqa_entries, scan_gqa_image_paths
from vfr.fact_extraction.from_universal_annotations import build_facts_from_records
from vfr.fact_extraction.coco_universal_to_facts import build_coco_facts_from_records
from vfr.io import emit


def build(path, annotations, builder=build_facts_from_records):
    emit(path, (f.to_dict() for f in builder(a.to_dict() for a in annotations)))


def main(a):
    images = a.data / "GQA_train_images_balanced"
    graphs = json.loads((a.data / "GQA_sceneGraphs/train_sceneGraphs.json").read_text())
    entries, _ = convert_scene_graphs(graphs, None, False, scan_gqa_image_paths(images), a.limit)
    del graphs
    build(a.work / "gqa.jsonl", convert_gqa_entries(entries, images, source_dataset="gqa_train_balanced"))
    del entries
    images = a.data / "COCOtrain2017"
    annotations = a.data / "COCO2017_annotations"
    captions, _ = clean_coco_captions(json.loads((annotations / "captions_train2017.json").read_text()), None)
    build(a.work / "counts.jsonl", convert_coco_records(captions, images, a.limit, "coco_train2017_captions"))
    rows, _ = convert_coco_instances_and_captions(
        json.loads((annotations / "instances_train2017.json").read_text()),
        captions,
        images,
        limit=a.limit,
        max_relations_per_image=None,
        source_dataset="coco_train2017",
    )
    build(a.work / "relations.jsonl", rows, build_coco_facts_from_records)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data"))
    p.add_argument("--work", type=Path, default=Path("work"))
    p.add_argument("--limit", type=int)
    main(p.parse_args())
