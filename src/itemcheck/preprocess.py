"""Image loading and preprocessing shared by training, evaluation, the API and ONNX export.

The model input is defined here and must be reproduced exactly by any app that runs the
exported ONNX model (see docs/APP_INTEGRATION.md):

1. Decode to RGB and apply the EXIF orientation (phone photos are often stored rotated).
2. Letterbox: scale so the longest side equals ``size``, keep aspect ratio, and pad the
   shorter side with black (0) on both sides equally to get ``size`` x ``size``.
3. Scale to 0-1, subtract the mean and divide by the std per channel (ImageNet values).
4. Lay out as float32 NCHW.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ImageInput = Union[str, Path, bytes, Image.Image, np.ndarray]


def load_image(src: ImageInput) -> np.ndarray:
    """Load an image from a path, raw bytes, PIL image or RGB array as RGB uint8 (H, W, 3)."""
    if isinstance(src, np.ndarray):
        arr = src
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        if arr.ndim != 3 or arr.shape[2] not in (3, 4):
            raise ValueError(f"Unsupported array shape {arr.shape}")
        return np.ascontiguousarray(arr[..., :3].astype(np.uint8))
    if isinstance(src, Image.Image):
        img = src
    elif isinstance(src, (bytes, bytearray)):
        img = Image.open(io.BytesIO(src))
    elif isinstance(src, (str, Path)):
        img = Image.open(src)
    else:
        raise TypeError(f"Unsupported image input type: {type(src).__name__}")
    img = ImageOps.exif_transpose(img)
    return np.asarray(img.convert("RGB"), dtype=np.uint8)


def letterbox(img: np.ndarray, size: int) -> np.ndarray:
    """Resize keeping aspect ratio so the longest side is ``size``, then pad to a square."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    interp = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    resized = cv2.resize(img, (nw, nh), interpolation=interp)
    out = np.zeros((size, size, 3), dtype=np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = resized
    return out


def normalize(img: np.ndarray, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """RGB uint8 (H, W, 3) -> float32 (3, H, W), normalised."""
    x = img.astype(np.float32) / 255.0
    x = (x - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(x.transpose(2, 0, 1))


def to_model_input(img: np.ndarray, size: int, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> np.ndarray:
    """RGB uint8 image -> float32 (3, size, size) model input."""
    return normalize(letterbox(img, size), mean, std)
