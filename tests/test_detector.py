"""Multi-item photos: box CSV parsing, cropping, the detect -> check flow, and a tiny training run."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from itemcheck.config import DEFAULTS
from itemcheck.decision import RETAKE, item_verdict, specs_from_dicts
from itemcheck.detect import MultiItemChecker, PackageDetector, crop_with_padding, read_boxes_csv

ROOT = Path(__file__).resolve().parents[1]
SPECS = specs_from_dicts(DEFAULTS["labels"])


class StubPredictor:
    """Says every crop is fine; records the crops it was given."""
    quality_cfg = DEFAULTS["quality"]
    check_photo_quality = True
    label_names = [s.name for s in SPECS]
    thresholds = {s.name: 0.5 for s in SPECS}

    def __init__(self):
        self.calls = []

    def check_items(self, images, names=None, quality_gate=None):
        self.calls.append((images, names, quality_gate))
        return [{"image": n, **item_verdict([0.99, 0.01, 0.01], SPECS, self.thresholds, 0.3)} for n in names]


class StubDetector:
    def __init__(self, boxes):
        self.boxes = boxes

    def detect(self, img, max_items=10):
        return [{"box": b, "score": 0.9} for b in self.boxes]


def _photo(h=400, w=640, seed=0):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (h, w, 3), dtype=np.uint8)  # noisy = sharp, mid brightness


def test_read_boxes_csv(tmp_path):
    p = tmp_path / "boxes.csv"
    p.write_text("image,x1,y1,x2,y2\na.jpg,1,2,30,40\na.jpg,50,2,90,40\nempty.jpg,,,,\n", encoding="utf-8")
    boxes = read_boxes_csv(p)
    assert boxes["a.jpg"] == [[1, 2, 30, 40], [50, 2, 90, 40]] and boxes["empty.jpg"] == []
    p.write_text("image,x1,y1,x2,y2\na.jpg,30,2,10,40\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_boxes_csv(p)


def test_crop_with_padding_stays_inside_image():
    img = _photo(100, 200)
    crop = crop_with_padding(img, [0, 0, 50, 50], pad=0.2)
    assert crop.shape == (60, 60, 3)
    # box 50x40 padded by 25 px / 20 px each side, clipped at the right and bottom edges
    assert crop_with_padding(img, [150, 60, 200, 100], 0.5).shape[:2] == (60, 75)


def test_each_detected_item_is_checked_separately():
    pred = StubPredictor()
    checker = MultiItemChecker(StubDetector([[10, 10, 200, 200], [300, 50, 600, 350]]), pred)
    res = checker.check_order([_photo()], names=["all.jpg"])
    assert res["summary"]["total"] == 2 and res["order_verdict"] == "DELIVERABLE"
    assert [it["image"] for it in res["items"]] == ["all.jpg#1", "all.jpg#2"]
    assert res["items"][1]["box"] == [300, 50, 600, 350] and res["items"][0]["photo"] == "all.jpg"
    assert pred.calls[0][2] is False  # crops skip the photo-quality gate (the whole photo passed it)


def test_no_package_or_bad_photo_means_retake():
    checker = MultiItemChecker(StubDetector([]), StubPredictor())
    res = checker.check_order([_photo()], names=["nothing.jpg"])
    assert res["items"][0]["verdict"] == RETAKE and "No package" in res["items"][0]["reasons"][0]
    dark = np.full((400, 640, 3), 5, np.uint8)
    res = MultiItemChecker(StubDetector([[0, 0, 10, 10]]), StubPredictor()).check_order([dark], names=["dark.jpg"])
    assert res["items"][0]["verdict"] == RETAKE and res["order_verdict"] == "NEEDS_REVIEW"


def test_detector_trains_and_loads(tmp_path):
    from itemcheck.train_detector import train_detector

    data = tmp_path / "multi"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_dataset.py"), "--multi",
                    "--out", str(data), "--n", "6"], check=True)
    path = train_detector(str(data / "boxes.csv"), str(data / "images"), str(tmp_path / "run"), epochs=1,
                          batch_size=2, pretrained=False, min_size=256, max_size=416, device="cpu")
    det = PackageDetector(path, device="cpu", score_threshold=0.0)
    dets = det.detect(_photo(), max_items=3)
    assert len(dets) <= 3 and all(len(d["box"]) == 4 for d in dets)
