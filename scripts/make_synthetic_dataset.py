"""Generate a small SYNTHETIC dataset of drawn 'parcels' to test the pipeline end to end.

These are cartoon boxes, not real photos: a model trained on them is useless on real
deliveries. Use them only to check that training, evaluation, export and the API run.

Single item per image (for the condition classifier):

    python scripts/make_synthetic_dataset.py --out data/synthetic --n 600
    python -m itemcheck.train --labels-csv data/synthetic/labels.csv --image-root data/synthetic/images \
        --no-pretrained --epochs 25 --lr 0.001 --output-dir runs/synthetic

Several items per image, with bounding boxes (for the package detector):

    python scripts/make_synthetic_dataset.py --multi --out data/synthetic_multi --n 300
    python -m itemcheck.train_detector --boxes-csv data/synthetic_multi/boxes.csv \
        --image-root data/synthetic_multi/images --no-pretrained --output-dir runs/detector_synthetic
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def _background(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    base = rng.integers(90, 200, size=3)
    img = np.clip(base + rng.normal(0, 18, (h, w, 3)), 0, 255).astype(np.uint8)
    # floor-tile lines so the image has texture (and passes the blur check)
    step = int(rng.integers(40, 90))
    color = (int(base[0]) - 40,) * 3
    for k in range(0, w, step):
        cv2.line(img, (k, 0), (k, h), color, 2)
    for k in range(0, h, step):
        cv2.line(img, (0, k), (w, k), color, 2)
    return img


def draw_parcel_at(img: np.ndarray, rng: np.random.Generator, box: tuple[int, int, int, int],
                   sealed: bool, leak: bool, damaged: bool) -> np.ndarray:
    """Draw one parcel filling ``box`` = (x0, y0, x1, y1). Returns the new image."""
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    r = max(6, min(w, h) // 10)
    box_color = tuple(int(c) for c in rng.integers([120, 150, 170], [160, 190, 215]))  # cardboard / kraft
    cv2.rectangle(img, (x0, y0), (x1, y1), box_color, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 80, 100), 2)

    if sealed:
        tape = img.copy()
        cv2.rectangle(tape, (x0, cy - r), (x1, cy + r), (230, 230, 210), -1)
        img = cv2.addWeighted(tape, 0.7, img, 0.3, 0)
        cv2.circle(img, (cx, cy), r + 2, (40, 40, 200), -1)          # seal sticker
        cv2.circle(img, (cx, cy), r + 2, (255, 255, 255), 2)
    else:
        cv2.line(img, (x0, cy), (x1, cy), (20, 20, 20), max(3, r // 2))  # open seam
        flap = np.array([[x0 + w // 4, cy], [x0 + w // 2, cy - h // 3], [x0 + 3 * w // 4, cy]], np.int32)
        cv2.fillPoly(img, [flap], tuple(int(c * 0.8) for c in box_color))

    if damaged:
        j = max(2, w // 20)
        pts = np.array([[x1 - w // 3 + int(rng.integers(-j, j)), y0], [x1, y0 + h // 3],
                        [x1 - w // 6, y0 + h // 5 + int(rng.integers(-j, j))]], np.int32)
        cv2.fillPoly(img, [pts], (50, 60, 70))                       # crushed corner
        for _ in range(4):
            a = (int(rng.integers(x0, x1)), int(rng.integers(y0, y1)))
            b = (a[0] + int(rng.integers(-w // 4, w // 4 + 1)), a[1] + int(rng.integers(-h // 4, h // 4 + 1)))
            cv2.line(img, a, b, (70, 80, 90), 3)                     # creases / tears

    if leak:
        for _ in range(int(rng.integers(2, 5))):
            c = (int(rng.integers(x0, x1)), int(rng.integers(cy, y1 + h // 8)))
            axes = (int(rng.integers(max(4, w // 20), max(5, w // 6))), int(rng.integers(max(3, h // 20), max(4, h // 5))))
            color = tuple(int(v) for v in rng.integers([10, 40, 90], [40, 90, 160]))  # gravy / oil (BGR)
            stain = img.copy()
            cv2.ellipse(stain, c, axes, float(rng.integers(0, 180)), 0, 360, color, -1)
            img = cv2.addWeighted(stain, 0.75, img, 0.25, 0)
    return img


def draw_parcel(rng: np.random.Generator, size: int, sealed: bool, leak: bool, damaged: bool) -> np.ndarray:
    """One parcel roughly centred in a size x size image."""
    img = _background(rng, size, size)
    w, h = int(rng.integers(size * 0.45, size * 0.7)), int(rng.integers(size * 0.35, size * 0.55))
    cx, cy = size // 2 + int(rng.integers(-30, 30)), size // 2 + int(rng.integers(-30, 30))
    return draw_parcel_at(img, rng, (cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2), sealed, leak, damaged)


def draw_multi(rng: np.random.Generator, width: int, height: int) -> tuple[np.ndarray, list[tuple[int, int, int, int]]]:
    """1-3 parcels in separate cells of a 3-column grid. Returns the image and the boxes."""
    img = _background(rng, height, width)
    n = int(rng.integers(1, 4))
    cells = rng.permutation(3)[:n]
    cell_w = width // 3
    boxes = []
    for cell in cells:
        bw = int(rng.integers(cell_w * 0.55, cell_w * 0.85))
        bh = int(rng.integers(height * 0.3, height * 0.6))
        x0 = int(cell * cell_w + rng.integers(4, max(5, cell_w - bw - 4)))
        y0 = int(rng.integers(4, max(5, height - bh - 4)))
        box = (x0, y0, x0 + bw, y0 + bh)
        img = draw_parcel_at(img, rng, box, rng.random() < 0.6, rng.random() < 0.3, rng.random() < 0.3)
        boxes.append(box)
    return img, boxes


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--size", type=int, default=400, help="image size (single-item mode)")
    p.add_argument("--multi", action="store_true", help="several parcels per image + boxes.csv")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--unknown-rate", type=float, default=0.05, help="share of label cells left blank")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    if a.multi:
        with open(out / "boxes.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "x1", "y1", "x2", "y2"])
            for i in range(a.n):
                img, boxes = draw_multi(rng, 640, 400)
                name = f"multi_{i:05d}.jpg"
                cv2.imwrite(str(out / "images" / name), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                for b in boxes:
                    w.writerow([name, *b])
        print(f"Wrote {a.n} multi-item images to {out / 'images'} and boxes to {out / 'boxes.csv'}")
        return

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "sealed", "leak", "damaged"])
        for i in range(a.n):
            sealed, leak, damaged = rng.random() < 0.6, rng.random() < 0.3, rng.random() < 0.3
            name = f"synthetic_{i:05d}.jpg"
            cv2.imwrite(str(out / "images" / name), draw_parcel(rng, a.size, sealed, leak, damaged),
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            cells = [int(v) if rng.random() >= a.unknown_rate else "" for v in (sealed, leak, damaged)]
            w.writerow([name, *cells])
    print(f"Wrote {a.n} synthetic images to {out / 'images'} and labels to {out / 'labels.csv'}")


if __name__ == "__main__":
    main()
