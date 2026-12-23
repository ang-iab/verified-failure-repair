from collections import defaultdict
from typing import Any, Optional


def clean_coco_captions(
    source: dict[str, Any], captions_per_image: Optional[int] = 5
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if captions_per_image is not None and captions_per_image <= 0:
        raise ValueError("captions_per_image must be positive")

    images = source.get("images")
    annotations = source.get("annotations")
    if not isinstance(images, list) or not isinstance(annotations, list):
        raise ValueError("COCO caption JSON must contain images and annotations lists")

    captions_by_image: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for annotation in annotations:
        image_id = int(annotation["image_id"])
        annotation_id = int(annotation["id"])
        caption = str(annotation["caption"]).strip()
        captions_by_image[image_id].append((annotation_id, caption))

    records: list[dict[str, Any]] = []
    short_images = 0
    truncated_images = 0
    for image in sorted(images, key=lambda item: int(item["id"])):
        image_id = int(image["id"])
        ordered_captions = [caption for _, caption in sorted(captions_by_image.get(image_id, []))]
        if captions_per_image is not None:
            short_images += len(ordered_captions) < captions_per_image
            truncated_images += len(ordered_captions) > captions_per_image
        records.append(
            {
                "image_name": str(image["file_name"]),
                "image_id": image_id,
                "captions": (
                    ordered_captions if captions_per_image is None else ordered_captions[:captions_per_image]
                ),
            }
        )

    return records, {
        "images": len(records),
        "annotations": len(annotations),
        "short_images": short_images,
        "truncated_images": truncated_images,
    }
