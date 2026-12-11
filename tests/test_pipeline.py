"""End-to-end: synthetic data -> train -> predict -> ONNX export -> ONNX predict (-> API)."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from itemcheck.config import load_config
from itemcheck.data import assign_splits, read_labels_csv
from itemcheck.decision import specs_from_dicts
from itemcheck.preprocess import load_image

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    out = tmp_path_factory.mktemp("synthetic")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_synthetic_dataset.py"),
                    "--out", str(out), "--n", "80", "--size", "256"], check=True)
    return out


@pytest.fixture(scope="module")
def trained(synthetic, tmp_path_factory):
    from itemcheck.train import train

    cfg = load_config(ROOT / "configs" / "default.yaml")
    cfg["data"].update(labels_csv=str(synthetic / "labels.csv"), image_root=str(synthetic / "images"), num_workers=0)
    cfg["model"].update(pretrained=False, img_size=128)
    cfg["train"].update(epochs=2, batch_size=16, freeze_backbone_epochs=1,
                        output_dir=str(tmp_path_factory.mktemp("run")))
    return train(cfg, device="cpu")


def test_csv_parsing_and_splits(synthetic):
    specs = specs_from_dicts(load_config()["labels"])
    recs = read_labels_csv(synthetic / "labels.csv", specs)
    assert len(recs) == 80
    splits = assign_splits(recs, 0.15, 0.15, seed=1)
    assert sum(len(v) for v in splits.values()) == 80
    assert splits["train"] and splits["val"]
    names = [r.image for v in splits.values() for r in v]
    assert len(set(names)) == 80


def test_training_writes_outputs(trained):
    run = trained.parent
    for f in ["best.pt", "metrics.json", "history.csv", "splits.csv", "config.yaml"]:
        assert (run / f).exists(), f
    metrics = json.loads((run / "metrics.json").read_text())
    assert set(metrics["val"]["labels"]) == {"sealed", "leak", "damaged"}


def test_predict_and_onnx_match(trained, synthetic):
    from itemcheck.export import export_onnx
    from itemcheck.predictor import load_predictor

    images = sorted((synthetic / "images").glob("*.jpg"))[:4]
    torch_pred = load_predictor(trained, device="cpu")
    res = torch_pred.check_order([str(p) for p in images])
    assert res["order_verdict"] in {"DELIVERABLE", "NEEDS_REVIEW", "FLAGGED"}
    assert len(res["items"]) == 4 and res["items"][0]["image"] == images[0].name
    assert set(res["items"][0]["checks"]) == {"sealed", "leak", "damaged"}

    onnx_path, meta_path = export_onnx(trained, trained.parent / "model.onnx")
    onnx_pred = load_predictor(onnx_path)
    loaded = [load_image(p) for p in images]
    np.testing.assert_allclose(torch_pred.predict_probs(loaded), onnx_pred.predict_probs(loaded), atol=1e-3)
    meta = json.loads(meta_path.read_text())
    assert meta["input"]["name"] == "image" and meta["output"]["name"] == "probs"

    # The ONNX path (what the Docker image runs) must work without PyTorch installed.
    code = ("import sys; sys.modules['torch'] = None; sys.path.insert(0, sys.argv[1]);"
            "from itemcheck.predictor import load_predictor;"
            "print(load_predictor(sys.argv[2]).check_order([sys.argv[3]])['order_verdict'])")
    out = subprocess.run([sys.executable, "-c", code, str(ROOT / "src"), str(onnx_path), str(images[0])],
                         check=True, capture_output=True, text=True)
    assert out.stdout.strip() in {"DELIVERABLE", "NEEDS_REVIEW", "FLAGGED"}


@pytest.mark.skipif(importlib.util.find_spec("multipart") is None or importlib.util.find_spec("httpx") is None,
                    reason="python-multipart / httpx not installed")
def test_api(trained, synthetic, monkeypatch):
    from fastapi.testclient import TestClient

    monkeypatch.setenv("ITEMCHECK_MODEL", str(trained))
    from itemcheck import api

    images = sorted((synthetic / "images").glob("*.jpg"))[:2]
    with TestClient(api.app) as client:
        assert client.get("/health").json()["status"] == "ok"
        files = [("files", (p.name, p.read_bytes(), "image/jpeg")) for p in images]
        r = client.post("/check-order", files=files)
        assert r.status_code == 200, r.text
        assert r.json()["summary"]["total"] == 2
        bad = client.post("/check-item", files={"file": ("x.jpg", b"not an image", "image/jpeg")})
        assert bad.status_code == 400
