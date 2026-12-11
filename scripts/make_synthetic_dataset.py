"""Generate a small SYNTHETIC dataset of drawn 'parcels' to test the pipeline end to end.

These are cartoon boxes, not real photos: a model trained on them is useless on real
deliveries. Use them only to check that training, evaluation, export and the API run.

    python scripts/make_synthetic_dataset.py --out data/synthetic --n 300
    python -m itemcheck.train --labels-csv data/synthetic/labels.csv --image-root data/synthetic/images \
        --no-pretrained --epochs 5 --output-dir runs/synthetic
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np


def _background(rng: np.random.Generator, size: int) -> np.ndarray:
    base = rng.integers(90, 200, size=3)
    img = np.clip(base + rng.normal(0, 18, (size, size, 3)), 0, 255).astype(np.uint8)
    # floor-tile lines so the image has texture (and passes the blur check)
    step = int(rng.integers(40, 90))
    for k in range(0, size, step):
        cv2.line(img, (k, 0), (k, size), (int(base[0]) - 40,) * 3, 2)
        cv2.line(img, (0, k), (size, k), (int(base[0]) - 40,) * 3, 2)
    return img


def draw_parcel(rng: np.random.Generator, size: int, sealed: bool, leak: bool, damaged: bool) -> np.ndarray:
    img = _background(rng, size)
    w, h = int(rng.integers(size * 0.45, size * 0.7)), int(rng.integers(size * 0.35, size * 0.55))
    cx, cy = size // 2 + int(rng.integers(-30, 30)), size // 2 + int(rng.integers(-30, 30))
    x0, y0, x1, y1 = cx - w // 2, cy - h // 2, cx + w // 2, cy + h // 2
    box_color = tuple(int(c) for c in rng.integers([120, 150, 170], [160, 190, 215]))  # cardboard / kraft
    cv2.rectangle(img, (x0, y0), (x1, y1), box_color, -1)
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 80, 100), 2)

    if sealed:
        tape = img.copy()
        cv2.rectangle(tape, (x0, cy - 12), (x1, cy + 12), (230, 230, 210), -1)
        img = cv2.addWeighted(tape, 0.7, img, 0.3, 0)
        cv2.circle(img, (cx, cy), 14, (40, 40, 200), -1)          # seal sticker
        cv2.circle(img, (cx, cy), 14, (255, 255, 255), 2)
    else:
        cv2.line(img, (x0, cy), (x1, cy), (20, 20, 20), 6)          # open seam
        flap = np.array([[x0 + w // 4, cy], [x0 + w // 2, cy - h // 3], [x0 + 3 * w // 4, cy]], np.int32)
        cv2.fillPoly(img, [flap], tuple(int(c * 0.8) for c in box_color))

    if damaged:
        pts = np.array([[x1 - w // 3 + int(rng.integers(-10, 10)), y0], [x1, y0 + h // 3],
                        [x1 - w // 6, y0 + h // 5 + int(rng.integers(-8, 8))]], np.int32)
        cv2.fillPoly(img, [pts], (50, 60, 70))                       # crushed corner
        for _ in range(4):
            a = (int(rng.integers(x0, x1)), int(rng.integers(y0, y1)))
            b = (a[0] + int(rng.integers(-60, 60)), a[1] + int(rng.integers(-40, 40)))
            cv2.line(img, a, b, (70, 80, 90), 3)                     # creases / tears

    if leak:
        for _ in range(int(rng.integers(2, 5))):
            c = (int(rng.integers(x0, x1)), int(rng.integers(cy, y1 + 30)))
            axes = (int(rng.integers(10, 35)), int(rng.integers(8, 25)))
            color = tuple(int(v) for v in rng.integers([10, 40, 90], [40, 90, 160]))  # gravy / oil (BGR)
            stain = img.copy()
            cv2.ellipse(stain, c, axes, float(rng.integers(0, 180)), 0, 360, color, -1)
            img = cv2.addWeighted(stain, 0.75, img, 0.25, 0)
    return img


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--size", type=int, default=400)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--unknown-rate", type=float, default=0.05, help="share of label cells left blank")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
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
