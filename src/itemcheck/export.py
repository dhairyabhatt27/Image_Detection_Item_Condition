"""Export a trained checkpoint to ONNX for phones (ONNX Runtime Mobile) or servers.

    python -m itemcheck.export --checkpoint runs/exp/best.pt --out runs/exp/model.onnx

Writes model.onnx (input "image": float32 [N,3,S,S], output "probs": float32 [N,L],
already passed through a sigmoid) and model.json with labels, thresholds and the exact
preprocessing the app must apply. The export is checked against PyTorch before returning.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import nn

from .model import load_checkpoint

PREPROCESSING = (
    "1) decode as RGB and apply EXIF orientation; "
    "2) letterbox: resize so the longest side = img_size keeping aspect ratio, pad the short side "
    "equally on both sides with black (0) to img_size x img_size; "
    "3) x = (pixel / 255 - mean) / std per channel; 4) float32 NCHW."
)


class _WithSigmoid(nn.Module):
    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.model(image))


def export_onnx(checkpoint: str | Path, out: str | Path, opset: int = 17) -> tuple[Path, Path]:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, meta = load_checkpoint(checkpoint, "cpu")
    wrapped = _WithSigmoid(model).eval()
    size = int(meta["img_size"])
    dummy = torch.randn(2, 3, size, size)
    # dynamo=False uses the classic TorchScript exporter (no extra onnxscript dependency).
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(
            wrapped, (dummy,), str(out),
            input_names=["image"], output_names=["probs"],
            dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
            opset_version=opset, dynamo=False,
        )

    meta_out = {
        **meta,
        "format": "itemcheck-onnx-v1",
        "input": {"name": "image", "dtype": "float32", "shape": ["batch", 3, size, size], "layout": "NCHW",
                  "preprocessing": PREPROCESSING},
        "output": {"name": "probs", "dtype": "float32", "shape": ["batch", len(meta["labels"])],
                   "meaning": "P(label is true) per label, in the order of 'labels'"},
    }
    meta_path = out.with_suffix(".json")
    meta_path.write_text(json.dumps(meta_out, indent=2), encoding="utf-8")

    # Verify: ONNX Runtime output must match PyTorch.
    import onnxruntime as ort
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    x = torch.randn(3, 3, size, size)
    with torch.no_grad():
        ref = wrapped(x).numpy()
    got = sess.run(None, {"image": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    if diff > 1e-3:
        raise RuntimeError(f"ONNX output differs from PyTorch by {diff:.2e}")
    print(f"[export] {out} ({out.stat().st_size / 1e6:.1f} MB), max diff vs PyTorch {diff:.1e}")
    print(f"[export] {meta_path}")
    return out, meta_path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Export a checkpoint to ONNX.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", help="default: model.onnx next to the checkpoint")
    p.add_argument("--opset", type=int, default=17)
    a = p.parse_args(argv)
    out = a.out or str(Path(a.checkpoint).with_name("model.onnx"))
    export_onnx(a.checkpoint, out, a.opset)


if __name__ == "__main__":
    main()
