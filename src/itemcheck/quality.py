"""Photo quality gate: reject photos that are too small, blurry, dark, bright or blank.

A model asked to judge a blurry photo will still output a number, so these checks run
first and turn bad photos into a RETAKE request instead of a guess.
"""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

_ANALYSIS_WIDTH = 512  # large photos are shrunk to this width before measuring blur, so the threshold is stable


def check_quality(img_rgb: np.ndarray, cfg: dict[str, Any]) -> dict[str, Any]:
    """Return {"ok": bool, "issues": [...], "metrics": {...}} for an RGB uint8 image."""
    if img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image of shape (H, W, 3)")
    h, w = img_rgb.shape[:2]
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    # Only shrink, never enlarge: upscaling a small sharp photo would smooth it and make it look blurry.
    if w > _ANALYSIS_WIDTH:
        small = cv2.resize(gray, (_ANALYSIS_WIDTH, max(1, round(h * _ANALYSIS_WIDTH / w))), interpolation=cv2.INTER_AREA)
    else:
        small = gray
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())

    issues: list[str] = []
    if min(h, w) < cfg.get("min_side", 200):
        issues.append(f"Image too small ({w}x{h}); move closer or use a higher resolution")
    if contrast < cfg.get("min_contrast", 12):
        issues.append("Image looks blank; make sure the item is in frame and the lens is not covered")
    elif blur < cfg.get("blur_threshold", 60.0):
        issues.append("Image is blurry; hold the phone steady and tap to focus")
    if brightness < cfg.get("min_brightness", 40):
        issues.append("Image is too dark; turn on the flash or move to better light")
    elif brightness > cfg.get("max_brightness", 230):
        issues.append("Image is overexposed; avoid direct glare")

    return {
        "ok": not issues,
        "issues": issues,
        "metrics": {
            "width": int(w),
            "height": int(h),
            "blur": round(blur, 1),
            "brightness": round(brightness, 1),
            "contrast": round(contrast, 1),
        },
    }
