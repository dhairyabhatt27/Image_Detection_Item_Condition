"""Data helper scripts: Label Studio export conversion and folders -> CSV."""

import csv
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_labelstudio_conversion():
    ls = _load("labelstudio_to_csv")
    tasks = [
        {"data": {"image": "/data/upload/3/1a2b3c4d-curry.jpg"},
         "annotations": [{"result": [
             {"type": "choices", "from_name": "sealed", "value": {"choices": ["yes"]}},
             {"type": "choices", "from_name": "leak", "value": {"choices": ["no"]}},
             {"type": "choices", "from_name": "damaged", "value": {"choices": ["can't tell"]}},
         ]}]},
        {"data": {"image": "/data/local-files/?d=photos%2Forder7.jpg"},
         "annotations": [{"result": [
             {"type": "rectanglelabels", "from_name": "package", "original_width": 1000, "original_height": 500,
              "value": {"x": 10, "y": 20, "width": 30, "height": 40, "rectanglelabels": ["package"]}},
         ]}]},
        {"data": {"image": "/data/upload/3/deadbeef-skip.jpg"}, "annotations": [{"was_cancelled": True, "result": []}]},
    ]
    labels, boxes, skipped = ls.convert(tasks)
    assert labels == [["curry.jpg", "1", "0", ""]]
    assert boxes == [["photos/order7.jpg", 100.0, 100.0, 400.0, 300.0]]
    assert skipped == 1
    assert ls.image_name("/data/upload/3/1a2b3c4d-curry.jpg", keep_upload_prefix=True) == "1a2b3c4d-curry.jpg"


def test_folders_to_csv(tmp_path):
    root = tmp_path / "images"
    for folder, n in [("ok", 2), ("leak", 1), ("random", 1)]:
        (root / folder).mkdir(parents=True)
        for i in range(n):
            (root / folder / f"{i}.jpg").write_bytes(b"x")
    out = tmp_path / "labels.csv"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "folders_to_csv.py"), "--root", str(root), "--out", str(out)],
                   check=True, capture_output=True)
    rows = list(csv.reader(open(out, encoding="utf-8")))
    assert rows[0] == ["image", "sealed", "leak", "damaged"]
    assert ["leak/0.jpg", "", "1", ""] in rows and ["ok/1.jpg", "1", "0", "0"] in rows
    assert len(rows) == 4  # header + 3 images; the unknown "random" folder is ignored
