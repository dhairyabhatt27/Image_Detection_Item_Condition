"""Convert a Label Studio JSON export into labels.csv (and boxes.csv for multi-item photos).

Set up the Label Studio project with docs/labelstudio_config.xml, label the photos, then
use Export -> JSON and run:

    python scripts/labelstudio_to_csv.py export.json --labels-out data/labels.csv --boxes-out data/boxes.csv

* Choices "yes" -> 1, "no" -> 0, anything else (e.g. "can't tell") or missing -> blank.
* Rectangles named "package" become rows in boxes.csv, in pixels.
* The latest non-cancelled annotation of each task is used; tasks without one are skipped.
* Image paths: Label Studio uploads are stored as "<8 hex chars>-<original name>"; that
  prefix is removed (use --keep-upload-prefix to keep it). For local-file storage
  ("/data/local-files/?d=photos/x.jpg") the path after "d=" is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path, PurePosixPath
from urllib.parse import parse_qs, unquote, urlparse

LABELS = ("sealed", "leak", "damaged")
YES, NO = {"yes", "1", "true"}, {"no", "0", "false"}
_UPLOAD_PREFIX = re.compile(r"^[0-9a-f]{8}-")


def image_name(url: str, keep_upload_prefix: bool = False) -> str:
    parsed = urlparse(url)
    q = parse_qs(parsed.query)
    if "d" in q:  # local files storage
        return unquote(q["d"][0]).lstrip("/")
    name = PurePosixPath(unquote(parsed.path)).name
    return name if keep_upload_prefix else _UPLOAD_PREFIX.sub("", name)


def convert(tasks: list[dict], keep_upload_prefix: bool = False) -> tuple[list[list], list[list], int]:
    label_rows, box_rows, skipped = [], [], 0
    for task in tasks:
        anns = [a for a in task.get("annotations", []) if not a.get("was_cancelled")]
        if not anns:
            skipped += 1
            continue
        result = anns[-1].get("result", [])
        url = task.get("data", {}).get("image")
        if not url:
            skipped += 1
            continue
        name = image_name(url, keep_upload_prefix)
        values: dict[str, str] = {}
        for r in result:
            v = r.get("value", {})
            if r.get("type") == "choices" and r.get("from_name") in LABELS:
                choice = (v.get("choices") or [""])[0].strip().lower()
                values[r["from_name"]] = "1" if choice in YES else "0" if choice in NO else ""
            elif r.get("type") == "rectanglelabels" and "package" in [s.lower() for s in v.get("rectanglelabels", [])]:
                w, h = r.get("original_width"), r.get("original_height")
                if not w or not h:
                    continue
                x1, y1 = v["x"] / 100 * w, v["y"] / 100 * h
                box_rows.append([name, round(x1, 1), round(y1, 1),
                                 round(x1 + v["width"] / 100 * w, 1), round(y1 + v["height"] / 100 * h, 1)])
        if any(values.get(k) for k in LABELS):
            label_rows.append([name] + [values.get(k, "") for k in LABELS])
    return label_rows, box_rows, skipped


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("export", help="Label Studio JSON export file")
    p.add_argument("--labels-out", default="data/labels.csv")
    p.add_argument("--boxes-out", default="data/boxes.csv")
    p.add_argument("--keep-upload-prefix", action="store_true")
    a = p.parse_args()

    tasks = json.loads(Path(a.export).read_text(encoding="utf-8"))
    label_rows, box_rows, skipped = convert(tasks, a.keep_upload_prefix)
    if label_rows:
        Path(a.labels_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.labels_out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["image", *LABELS], *label_rows])
    if box_rows:
        Path(a.boxes_out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.boxes_out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["image", "x1", "y1", "x2", "y2"], *box_rows])
    print(f"{len(label_rows)} labeled photos -> {a.labels_out if label_rows else '(none)'}; "
          f"{len(box_rows)} boxes -> {a.boxes_out if box_rows else '(none)'}; {skipped} tasks skipped")


if __name__ == "__main__":
    main()
