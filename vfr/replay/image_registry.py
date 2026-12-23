"""Image identity, validation, and hashing utilities."""

from __future__ import annotations

import hashlib
import math
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def resolve_repo_path(repo_root: Path, value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (repo_root / path).resolve()


def repository_path(repo_root: Path, path: Path) -> str:
    resolved_root = repo_root.resolve()
    resolved = path.resolve()
    try:
        return resolved.relative_to(resolved_root).as_posix()
    except ValueError:
        return str(resolved)


def sha256_file(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _dct_basis(size: int = 32) -> np.ndarray:
    basis = np.zeros((size, size), dtype=np.float64)
    scale0 = math.sqrt(1.0 / size)
    scale = math.sqrt(2.0 / size)
    for k in range(size):
        for n in range(size):
            basis[k, n] = (scale0 if k == 0 else scale) * math.cos(math.pi * (2 * n + 1) * k / (2 * size))
    return basis


def perceptual_hash(image: Image.Image, *, hash_size: int = 8) -> str:
    size = 32
    gray = image.convert("L").resize((size, size), Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float64)
    basis = _dct_basis(size)
    dct = basis @ pixels @ basis.T
    low = dct[:hash_size, :hash_size]
    values = low.flatten()
    median = float(np.median(values[1:]))
    bits = values > median
    width = (len(bits) + 3) // 4
    number = 0
    for bit in bits:
        number = (number << 1) | int(bit)
    return f"{number:0{width}x}"


def inspect_image(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        image.load()
        width, height = image.size
        if width <= 0 or height <= 0:
            raise ValueError(f"invalid image dimensions for {path}: {image.size}")
        phash = perceptual_hash(image)
        image_format = image.format
    return {
        "sha256": sha256_file(path),
        "phash": phash,
        "width": width,
        "height": height,
        "format": image_format,
    }


def canonical_image_key(source_dataset: str, image_id: str | int) -> str:
    dataset = source_dataset.strip().lower()
    if dataset in {
        "coco_train2017",
        "coco_train2017_captions",
        "llava_instruct_150k",
        "vqav2",
        "coco_captions",
    }:
        dataset = "coco"
    return f"{dataset}:{str(image_id).lstrip('0') or '0'}"
