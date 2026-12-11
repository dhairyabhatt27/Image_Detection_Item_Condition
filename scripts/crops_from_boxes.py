"""Cut multi-item photos into one image per package, ready to label for the condition model.

When the detector is used, the condition model sees *crops*, which look different from
single-item photos (tighter framing, lower resolution). Training the condition model on
crops like these makes multi-item checking much more reliable.

From labeled boxes:
    python scripts/crops_from_boxes.py --boxes-csv data/boxes.csv --image-root data/box_images --out data/crops

From a trained detector (no box labels needed):
    python scripts/crops_from_boxes.py --detector runs/detector/detector.pt --image-root data/multi_photos --out data/crops

Writes the crops to <out>/images/ and <out>/labels.csv with empty label columns to fill
in (1 / 0 / blank). Then train with --labels-csv <out>/labels.csv --image-root <out>/images,
or merge the rows into your main labels.csv.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from itemcheck.detect import crop_with_padding, read_boxes_csv  # noqa: E402
from itemcheck.preprocess import load_image  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main() -> None:
    p = argparse.ArgumentParser(description="Export one crop per package for labeling.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--boxes-csv", help="labeled boxes (image,x1,y1,x2,y2)")
    src.add_argument("--detector", help="detector.pt to find packages automatically")
    p.add_argument("--image-root", required=True)
    p.add_argument("--out", default="data/crops")
    p.add_argument("--pad", type=float, default=0.08, help="padding around each box (same as the checker)")
    p.add_argument("--labels", default="sealed,leak,damaged", help="label columns to create")
    a = p.parse_args()

    root = Path(a.image_root)
    if a.boxes_csv:
        boxes = read_boxes_csv(a.boxes_csv)
    else:
        from itemcheck.detect import PackageDetector
        det = PackageDetector(a.detector)
        boxes = {}
        for f in sorted(q for q in root.rglob("*") if q.suffix.lower() in IMAGE_EXTS):
            boxes[f.relative_to(root).as_posix()] = [d["box"] for d in det.detect(load_image(f))]

    out_img = Path(a.out) / "images"
    out_img.mkdir(parents=True, exist_ok=True)
    label_cols = [c.strip() for c in a.labels.split(",") if c.strip()]
    rows = []
    for name, bxs in boxes.items():
        if not bxs:
            continue
        img = load_image(root / name)
        stem = Path(name).with_suffix("").as_posix().replace("/", "__")
        for k, b in enumerate(bxs, start=1):
            crop = crop_with_padding(img, b, a.pad)
            crop_name = f"{stem}__{k}.jpg"
            cv2.imwrite(str(out_img / crop_name), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
            rows.append([crop_name] + [""] * len(label_cols))
    with open(Path(a.out) / "labels.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["image", *label_cols], *rows])
    print(f"Wrote {len(rows)} crops to {out_img} and a labels template to {Path(a.out) / 'labels.csv'}")


if __name__ == "__main__":
    main()
