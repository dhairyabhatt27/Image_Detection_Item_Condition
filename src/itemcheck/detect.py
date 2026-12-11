"""Several items in one photo: find each package, crop it, and check each crop.

The detector is torchvision's Faster R-CNN with a MobileNetV3 backbone (BSD-3 licence,
fine for commercial apps) trained on a single class, "package". It only answers *where*
the items are; the condition model (see predictor.py) judges each crop.

Box labels are a CSV with one row per package::

    image,x1,y1,x2,y2
    order7_all_items.jpg,34,80,250,300
    order7_all_items.jpg,280,95,470,310

Coordinates are pixels in the original photo (after EXIF rotation).
"""

from __future__ import annotations

import csv
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from .decision import RETAKE, order_verdict
from .preprocess import ImageInput, load_image
from .quality import check_quality

DETECTOR_FORMAT = "itemcheck-detector-v1"


# ---------------------------------------------------------------- model

def build_detector(pretrained: bool = True, min_size: int = 512, max_size: int = 1024) -> nn.Module:
    """Faster R-CNN (MobileNetV3-Large FPN) with 2 classes: background and package.

    pretrained=True starts from COCO weights (downloaded once by torchvision, ~75 MB).
    """
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    if pretrained:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights="DEFAULT", min_size=min_size, max_size=max_size)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
    else:
        model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, num_classes=2,
                                                  min_size=min_size, max_size=max_size)
    return model


def save_detector(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": DETECTOR_FORMAT, "state_dict": state, "meta": meta}, path)


def load_detector(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != DETECTOR_FORMAT:
        raise ValueError(f"{path} is not an itemcheck detector checkpoint")
    meta = ckpt["meta"]
    model = build_detector(pretrained=False, min_size=meta["min_size"], max_size=meta["max_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, meta


# ---------------------------------------------------------------- data

def read_boxes_csv(csv_path: str | Path) -> dict[str, list[list[float]]]:
    """image -> list of [x1, y1, x2, y2]. A row with empty coordinates means 'no package'."""
    boxes: dict[str, list[list[float]]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        missing = {"image", "x1", "y1", "x2", "y2"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{csv_path} is missing columns {sorted(missing)}")
        for i, row in enumerate(reader, start=2):
            image = (row["image"] or "").strip()
            if not image:
                continue
            coords = [(row[k] or "").strip() for k in ("x1", "y1", "x2", "y2")]
            if not any(coords):
                boxes.setdefault(image, [])
                continue
            x1, y1, x2, y2 = (float(c) for c in coords)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"{csv_path} line {i}: box must have x2 > x1 and y2 > y1")
            boxes[image].append([x1, y1, x2, y2])
    if not boxes:
        raise ValueError(f"No rows in {csv_path}")
    return dict(boxes)


def split_images(images: Sequence[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    items = sorted(images)
    random.Random(seed).shuffle(items)
    n_val = max(1, round(len(items) * val_fraction)) if len(items) > 1 else 0
    return items[n_val:], items[:n_val]


class BoxDataset(Dataset):
    def __init__(self, boxes: dict[str, list[list[float]]], images: Sequence[str], image_root: str | Path, train: bool):
        self.boxes, self.images, self.root, self.train = boxes, list(images), Path(image_root), train

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int):
        name = self.images[idx]
        img = load_image(self.root / name)
        b = np.asarray(self.boxes[name], dtype=np.float32).reshape(-1, 4)
        if self.train and random.random() < 0.5:  # horizontal flip
            img = img[:, ::-1]
            w = img.shape[1]
            b = b.copy()
            b[:, [0, 2]] = w - b[:, [2, 0]]
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0  # np.array: writable, contiguous copy
        target = {"boxes": torch.from_numpy(b), "labels": torch.ones(len(b), dtype=torch.int64)}
        return x, target


def collate(batch):
    return tuple(zip(*batch))


# ---------------------------------------------------------------- evaluation

@torch.no_grad()
def evaluate_detector(model: nn.Module, loader, device, score_threshold: float, iou_threshold: float = 0.5) -> dict[str, Any]:
    """Precision / recall of package boxes at the given score threshold (greedy IoU matching)."""
    from torchvision.ops import box_iou

    model.eval()
    tp = fp = fn = 0
    for images, targets in loader:
        outputs = model([im.to(device) for im in images])
        for out, tgt in zip(outputs, targets):
            pred = out["boxes"][out["scores"] >= score_threshold].cpu()
            gt = tgt["boxes"]
            if len(gt) == 0:
                fp += len(pred)
                continue
            if len(pred) == 0:
                fn += len(gt)
                continue
            iou = box_iou(pred, gt)
            matched_gt: set[int] = set()
            for p in range(len(pred)):
                j = int(iou[p].argmax())
                if iou[p, j] >= iou_threshold and j not in matched_gt:
                    matched_gt.add(j)
                    tp += 1
                else:
                    fp += 1
            fn += len(gt) - len(matched_gt)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4), "recall": round(recall, 4),
            "score_threshold": score_threshold, "iou_threshold": iou_threshold}


# ---------------------------------------------------------------- inference

class PackageDetector:
    def __init__(self, checkpoint: str | Path, device: str | None = None, score_threshold: float | None = None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load_detector(checkpoint, self.device)
        self.score_threshold = float(score_threshold if score_threshold is not None else self.meta.get("score_threshold", 0.5))

    @torch.no_grad()
    def detect(self, img_rgb: np.ndarray, max_items: int = 10) -> list[dict[str, Any]]:
        x = torch.from_numpy(np.array(img_rgb)).permute(2, 0, 1).float().div(255.0).to(self.device)
        out = self.model([x])[0]
        keep = out["scores"] >= self.score_threshold
        boxes, scores = out["boxes"][keep].cpu().numpy(), out["scores"][keep].cpu().numpy()
        order = np.argsort(-scores)[:max_items]
        dets = [{"box": [round(float(v), 1) for v in boxes[i]], "score": round(float(scores[i]), 4)} for i in order]
        # left-to-right, top-to-bottom so item numbers are stable and easy to follow
        return sorted(dets, key=lambda d: (round(d["box"][1] / 100), d["box"][0]))


def crop_with_padding(img: np.ndarray, box: Sequence[float], pad: float) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = box
    px, py = (x2 - x1) * pad, (y2 - y1) * pad
    x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
    x2, y2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    return img[y1:y2, x1:x2]


def _photo_retake(name: str, reasons: list[str], quality: dict | None = None) -> dict[str, Any]:
    r = {"image": name, "verdict": RETAKE, "deliverable": False, "confidence": None, "reasons": reasons, "checks": {}}
    if quality is not None:
        r["quality"] = quality
    return r


class MultiItemChecker:
    """Detect packages in each photo, then run the condition predictor on every crop.

    Same interface as the single-item predictors (check_items / check_order), so the CLI
    and the API can use either.
    """

    def __init__(self, detector: PackageDetector, predictor, pad: float = 0.08, max_items: int = 10):
        self.detector, self.predictor, self.pad, self.max_items = detector, predictor, pad, max_items

    @property
    def label_names(self) -> list[str]:
        return self.predictor.label_names

    @property
    def thresholds(self) -> dict[str, float]:
        return self.predictor.thresholds

    def check_items(self, images: Sequence[ImageInput], names: Sequence[str] | None = None) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for i, src in enumerate(images):
            name = names[i] if names is not None else (Path(src).name if isinstance(src, (str, Path)) else f"photo_{i + 1}")
            img = load_image(src)
            quality = check_quality(img, self.predictor.quality_cfg) if self.predictor.check_photo_quality else None
            if quality is not None and not quality["ok"]:
                results.append(_photo_retake(name, quality["issues"], quality))
                continue
            dets = self.detector.detect(img, self.max_items)
            if not dets:
                results.append(_photo_retake(name, ["No package found in the photo; frame the item(s) clearly"], quality))
                continue
            crops = [crop_with_padding(img, d["box"], self.pad) for d in dets]
            crop_names = [f"{name}#{k + 1}" for k in range(len(dets))]
            # The whole photo already passed the quality gate; crops are judged on content only.
            for d, r in zip(dets, self.predictor.check_items(crops, crop_names, quality_gate=False)):
                results.append({**r, "photo": name, "box": d["box"], "detection_score": d["score"]})
        return results

    def check_order(self, images: Sequence[ImageInput], names: Sequence[str] | None = None) -> dict[str, Any]:
        return order_verdict(self.check_items(images, names))
