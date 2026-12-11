"""Build data/labels.csv from photos sorted into folders (the quickest way to start labeling).

    data/images/
        ok/          sealed, no leak, not damaged
        not_sealed/  seal missing/open/broken     (leak and damage left unknown)
        leak/        leakage or spill visible     (seal and damage left unknown)
        damaged/     packaging crushed/torn       (seal and leak left unknown)

    python scripts/folders_to_csv.py --root data/images --out data/labels.csv

For photos with several problems at once, or to mark everything you know about a photo,
edit the CSV afterwards (1 = yes, 0 = no, blank = unknown).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# folder name -> (sealed, leak, damaged); None = unknown
FOLDERS = {
    "ok": (1, 0, 0),
    "not_sealed": (0, None, None),
    "leak": (None, 1, None),
    "damaged": (None, None, 1),
}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="data/images")
    p.add_argument("--out", default="data/labels.csv")
    a = p.parse_args()
    root = Path(a.root)
    rows, unknown_dirs = [], []
    for d in sorted(x for x in root.iterdir() if x.is_dir()):
        if d.name not in FOLDERS:
            unknown_dirs.append(d.name)
            continue
        for f in sorted(d.rglob("*")):
            if f.suffix.lower() in IMAGE_EXTS:
                rows.append([f.relative_to(root).as_posix(), *("" if v is None else v for v in FOLDERS[d.name])])
    if unknown_dirs:
        print(f"Ignored folders (not one of {list(FOLDERS)}): {unknown_dirs}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "sealed", "leak", "damaged"])
        w.writerows(rows)
    counts = {k: sum(1 for r in rows if r[0].split("/")[0] == k) for k in FOLDERS}
    print(f"Wrote {len(rows)} rows to {a.out}: {counts}")


if __name__ == "__main__":
    main()
