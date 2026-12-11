"""Model construction and checkpoint save/load."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn

CHECKPOINT_FORMAT = "itemcheck-v1"


def build_model(name: str, num_labels: int, pretrained: bool = True) -> nn.Module:
    """A timm image backbone with a new multi-label head (one logit per label)."""
    return timm.create_model(name, pretrained=pretrained, num_classes=num_labels)


def model_norm(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    mean = tuple(float(v) for v in cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(float(v) for v in cfg.get("std", (0.229, 0.224, 0.225)))
    return mean, std


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    """Freeze or unfreeze everything except the classifier head."""
    head = {id(p) for p in model.get_classifier().parameters()}
    for p in model.parameters():
        if id(p) not in head:
            p.requires_grad = trainable


def save_checkpoint(path: str | Path, model: nn.Module, meta: dict[str, Any]) -> None:
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save({"format": CHECKPOINT_FORMAT, "state_dict": state, "meta": meta}, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    if ckpt.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not an itemcheck checkpoint")
    meta = ckpt["meta"]
    model = build_model(meta["model_name"], len(meta["labels"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model, meta
