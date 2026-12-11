"""Reading the labels CSV, splitting it, and the PyTorch dataset.

CSV format (see docs/DATA_COLLECTION.md)::

    image,sealed,leak,damaged,split
    order123_item1.jpg,1,0,0,
    order123_item2.jpg,0,1,,train

* ``image``: path relative to the image root folder.
* one column per label: 1 / 0, or blank (or ``?``) when unknown. Unknown values are
  ignored by the loss, so a photo can be labeled for just one question.
* ``split`` (optional): train / val / test. Blank rows are split randomly.
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .decision import LabelSpec
from .preprocess import IMAGENET_MEAN, IMAGENET_STD, letterbox, load_image, normalize

SPLITS = ("train", "val", "test")
_TRUE = {"1", "true", "yes", "y"}
_FALSE = {"0", "false", "no", "n"}
_UNKNOWN = {"", "?", "na", "n/a", "unknown", "-1"}


@dataclass
class Record:
    image: str
    labels: list[float | None]
    split: str | None = None


def _parse_value(raw: str | None, where: str) -> float | None:
    v = (raw or "").strip().lower()
    if v in _TRUE:
        return 1.0
    if v in _FALSE:
        return 0.0
    if v in _UNKNOWN:
        return None
    raise ValueError(f"{where}: expected 1/0 or blank, got {raw!r}")


def read_labels_csv(csv_path: str | Path, specs: Sequence[LabelSpec]) -> list[Record]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"Labels CSV not found: {csv_path}")
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fields = [c.strip() for c in (reader.fieldnames or [])]
        reader.fieldnames = fields
        missing = [c for c in ["image"] + [s.name for s in specs] if c not in fields]
        if missing:
            raise ValueError(f"{csv_path} is missing columns: {missing} (has {fields})")
        records: list[Record] = []
        skipped = 0
        for i, row in enumerate(reader, start=2):
            image = (row.get("image") or "").strip()
            if not image:
                continue
            labels = [_parse_value(row.get(s.name), f"{csv_path.name} line {i}, column {s.name}") for s in specs]
            if all(v is None for v in labels):
                skipped += 1
                continue
            split = (row.get("split") or "").strip().lower() or None
            if split is not None and split not in SPLITS:
                raise ValueError(f"{csv_path.name} line {i}: split must be one of {SPLITS}, got {split!r}")
            records.append(Record(image=image, labels=labels, split=split))
    if skipped:
        print(f"[data] skipped {skipped} rows with no labels at all")
    if not records:
        raise ValueError(f"No labeled rows in {csv_path}")
    return records


def assign_splits(records: Sequence[Record], val_fraction: float, test_fraction: float, seed: int) -> dict[str, list[Record]]:
    """Keep explicit splits; split the rest randomly, stratified by label combination."""
    out: dict[str, list[Record]] = {s: [] for s in SPLITS}
    groups: dict[tuple, list[Record]] = defaultdict(list)
    for r in records:
        if r.split:
            out[r.split].append(r)
        else:
            groups[tuple(r.labels)].append(r)
    rng = random.Random(seed)
    for key in sorted(groups, key=str):
        items = groups[key][:]
        rng.shuffle(items)
        n = len(items)
        n_test = round(n * test_fraction)
        n_val = round(n * val_fraction)
        if n >= 3 and n_val == 0 and val_fraction > 0:
            n_val = 1
        out["test"].extend(items[:n_test])
        out["val"].extend(items[n_test:n_test + n_val])
        out["train"].extend(items[n_test + n_val:])
    return out


def write_splits(splits: dict[str, list[Record]], specs: Sequence[LabelSpec], path: str | Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image"] + [s.name for s in specs] + ["split"])
        for split, recs in splits.items():
            for r in recs:
                w.writerow([r.image] + ["" if v is None else int(v) for v in r.labels] + [split])


def build_train_augment() -> A.Compose:
    """Augmentations that mimic real delivery photos without hiding the evidence.

    No random crops: cropping could cut off the broken seal or the stain that the label
    is about. Geometric changes are mild and the whole item stays in frame.
    """
    return A.Compose([
        A.HorizontalFlip(p=0.5),
        A.Affine(scale=(0.85, 1.1), translate_percent=(-0.05, 0.05), rotate=(-20, 20),
                 border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.7),
        A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.6),
        A.HueSaturationValue(hue_shift_limit=8, sat_shift_limit=20, val_shift_limit=15, p=0.4),
        A.OneOf([A.MotionBlur(blur_limit=(3, 7)), A.GaussNoise(std_range=(0.02, 0.06))], p=0.3),
        A.ImageCompression(quality_range=(50, 95), p=0.4),
    ])


class ItemDataset(Dataset):
    def __init__(self, records: Sequence[Record], image_root: str | Path, img_size: int,
                 train: bool = False, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        self.records = list(records)
        self.root = Path(image_root)
        self.img_size = img_size
        self.augment = build_train_augment() if train else None
        self.mean, self.std = mean, std

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        path = self.root / rec.image
        try:
            img = load_image(path)
        except Exception as e:  # make bad files easy to find
            raise RuntimeError(f"Could not read image {path}: {e}") from e
        img = letterbox(img, self.img_size)
        if self.augment is not None:
            img = self.augment(image=img)["image"]
        x = torch.from_numpy(normalize(img, self.mean, self.std))
        target = torch.tensor([0.0 if v is None else v for v in rec.labels], dtype=torch.float32)
        mask = torch.tensor([0.0 if v is None else 1.0 for v in rec.labels], dtype=torch.float32)
        return x, target, mask


def label_counts(records: Sequence[Record], specs: Sequence[LabelSpec]) -> dict[str, dict[str, int]]:
    counts = {}
    for j, s in enumerate(specs):
        vals = [r.labels[j] for r in records]
        counts[s.name] = {
            "yes": sum(1 for v in vals if v == 1.0),
            "no": sum(1 for v in vals if v == 0.0),
            "unknown": sum(1 for v in vals if v is None),
        }
    return counts


def pos_weights(records: Sequence[Record], n_labels: int) -> np.ndarray:
    """neg/pos ratio per label (clamped) so rare classes are not ignored by the loss."""
    w = np.ones(n_labels, dtype=np.float32)
    for j in range(n_labels):
        pos = sum(1 for r in records if r.labels[j] == 1.0)
        neg = sum(1 for r in records if r.labels[j] == 0.0)
        if pos and neg:
            w[j] = float(np.clip(neg / pos, 0.2, 10.0))
    return w
