"""Loading the YAML config, with built-in defaults for anything left out."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "labels": [
        {"name": "sealed", "good_when": "present", "problem": "Seal missing, open or broken"},
        {"name": "leak", "good_when": "absent", "problem": "Leakage or spill visible"},
        {"name": "damaged", "good_when": "absent", "problem": "Packaging crushed, torn or dented"},
    ],
    "model": {"name": "mobilenetv3_large_100", "pretrained": True, "img_size": 320},
    "data": {
        "labels_csv": "data/labels.csv",
        "image_root": "data/images",
        "val_fraction": 0.15,
        "test_fraction": 0.15,
        "num_workers": 2,
    },
    "train": {
        "epochs": 30,
        "batch_size": 32,
        "lr": 3e-4,
        "weight_decay": 1e-4,
        "freeze_backbone_epochs": 2,
        "early_stopping_patience": 6,
        "amp": True,
        "seed": 42,
        "output_dir": "runs/exp",
    },
    "quality": {
        "min_side": 200,
        "blur_threshold": 60.0,
        "min_brightness": 40,
        "max_brightness": 230,
        "min_contrast": 12,
    },
    "decision": {
        "default_threshold": 0.5,
        "uncertainty_margin": 0.3,
        "target_problem_recall": 0.95,
    },
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Return the defaults merged with the YAML file at ``path`` (if given)."""
    if path is None:
        return copy.deepcopy(DEFAULTS)
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    if not isinstance(user, dict):
        raise ValueError(f"Config {path} must be a YAML mapping")
    return _deep_merge(DEFAULTS, user)
