"""Inference: photos in, per-item and per-order verdicts out.

    from itemcheck.predictor import load_predictor
    p = load_predictor("runs/exp/best.pt")          # or "runs/exp/model.onnx"
    result = p.check_order(["item1.jpg", "item2.jpg"])
    print(result["order_verdict"])                  # DELIVERABLE / NEEDS_REVIEW / FLAGGED
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .config import DEFAULTS
from .decision import LabelSpec, item_verdict, order_verdict, specs_from_dicts
from .preprocess import ImageInput, load_image, to_model_input
from .quality import check_quality


class BasePredictor:
    """Shared logic: quality gate -> probabilities -> verdicts. Subclasses supply ``predict_probs``."""

    def __init__(self, specs: Sequence[LabelSpec], thresholds: dict[str, float], margin: float,
                 quality_cfg: dict[str, Any] | None, check_photo_quality: bool = True):
        self.specs = list(specs)
        self.thresholds = dict(thresholds)
        self.margin = float(margin)
        self.quality_cfg = dict(quality_cfg or DEFAULTS["quality"])
        self.check_photo_quality = check_photo_quality

    @property
    def label_names(self) -> list[str]:
        return [s.name for s in self.specs]

    def predict_probs(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """RGB uint8 images -> (N, L) array of P(label is true)."""
        raise NotImplementedError

    def check_items(self, images: Sequence[ImageInput], names: Sequence[str] | None = None,
                    batch_size: int = 16, quality_gate: bool | None = None) -> list[dict[str, Any]]:
        """``quality_gate`` overrides the predictor's photo-quality setting for this call (None = use it)."""
        if names is not None and len(names) != len(images):
            raise ValueError("names must match images")
        use_quality = self.check_photo_quality if quality_gate is None else quality_gate
        loaded = [load_image(img) for img in images]
        probs = np.zeros((len(loaded), len(self.specs)), dtype=np.float32)
        for start in range(0, len(loaded), batch_size):
            probs[start:start + batch_size] = self.predict_probs(loaded[start:start + batch_size])
        results = []
        for i, (img, p) in enumerate(zip(loaded, probs)):
            quality = check_quality(img, self.quality_cfg) if use_quality else None
            name = names[i] if names is not None else (
                Path(images[i]).name if isinstance(images[i], (str, Path)) else f"item_{i + 1}")
            results.append({"image": name, **item_verdict(p, self.specs, self.thresholds, self.margin, quality)})
        return results

    def check_order(self, images: Sequence[ImageInput], names: Sequence[str] | None = None) -> dict[str, Any]:
        return order_verdict(self.check_items(images, names))


class TorchPredictor(BasePredictor):
    def __init__(self, checkpoint: str | Path, device: str | None = None, **kwargs):
        import torch

        from .model import load_checkpoint

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, self.meta = load_checkpoint(checkpoint, self.device)
        _init_from_meta(self, self.meta, **kwargs)

    def predict_probs(self, images):
        torch = self._torch
        x = np.stack([to_model_input(img, self.meta["img_size"], self.meta["mean"], self.meta["std"]) for img in images])
        with torch.no_grad():
            logits = self.model(torch.from_numpy(x).to(self.device))
        return torch.sigmoid(logits.float()).cpu().numpy()


class OnnxPredictor(BasePredictor):
    """Runs the exported ONNX model (the same file the mobile app would use)."""

    def __init__(self, onnx_path: str | Path, meta_path: str | Path | None = None, **kwargs):
        import onnxruntime as ort

        onnx_path = Path(onnx_path)
        meta_path = Path(meta_path) if meta_path else onnx_path.with_suffix(".json")
        with open(meta_path, encoding="utf-8") as f:
            self.meta = json.load(f)
        self.session = ort.InferenceSession(str(onnx_path), providers=ort.get_available_providers())
        self.input_name = self.session.get_inputs()[0].name
        _init_from_meta(self, self.meta, **kwargs)

    def predict_probs(self, images):
        x = np.stack([to_model_input(img, self.meta["img_size"], self.meta["mean"], self.meta["std"]) for img in images])
        return self.session.run(None, {self.input_name: x})[0]


def _init_from_meta(pred: BasePredictor, meta: dict[str, Any], thresholds: dict[str, float] | None = None,
                    margin: float | None = None, check_photo_quality: bool = True) -> None:
    th = dict(meta["thresholds"])
    th.update(thresholds or {})
    BasePredictor.__init__(
        pred,
        specs_from_dicts(meta["labels"]),
        th,
        meta.get("uncertainty_margin", 0.3) if margin is None else margin,
        meta.get("quality"),
        check_photo_quality,
    )


def load_predictor(path: str | Path, device: str | None = None, **kwargs) -> BasePredictor:
    """Load a predictor from a .pt checkpoint or an .onnx export (with its .json next to it)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.suffix == ".onnx":
        return OnnxPredictor(path, **kwargs)
    return TorchPredictor(path, device=device, **kwargs)
