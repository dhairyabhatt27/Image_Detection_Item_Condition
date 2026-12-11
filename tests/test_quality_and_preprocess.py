import io

import cv2
import numpy as np
from PIL import Image

from itemcheck.config import DEFAULTS
from itemcheck.preprocess import letterbox, load_image, to_model_input
from itemcheck.quality import check_quality

Q = DEFAULTS["quality"]


def _textured(h=480, w=640, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 128, np.uint8)
    for k in range(0, w, 40):
        cv2.line(img, (k, 0), (k, h), (30, 30, 30), 2)
    for k in range(0, h, 40):
        cv2.line(img, (0, k), (w, k), (220, 220, 220), 2)
    return np.clip(img + rng.normal(0, 10, img.shape), 0, 255).astype(np.uint8)


def test_sharp_photo_passes():
    r = check_quality(_textured(), Q)
    assert r["ok"], r


def test_blurry_dark_blank_small_photos_fail():
    sharp = _textured()
    assert not check_quality(cv2.GaussianBlur(sharp, (31, 31), 12), Q)["ok"]
    assert not check_quality((sharp * 0.1).astype(np.uint8), Q)["ok"]
    assert not check_quality(np.full((480, 640, 3), 120, np.uint8), Q)["ok"]
    assert not check_quality(_textured(100, 120), Q)["ok"]


def test_small_sharp_photo_is_not_called_blurry():
    # Regression: small photos used to be upscaled before the blur check, which blurred them.
    small = cv2.resize(_textured(), (240, 240), interpolation=cv2.INTER_AREA)
    r = check_quality(small, Q)
    assert r["ok"], r


def test_letterbox_keeps_aspect_and_pads_center():
    img = np.full((100, 200, 3), 255, np.uint8)
    out = letterbox(img, 64)
    assert out.shape == (64, 64, 3)
    assert out[0, 32].sum() == 0 and out[32, 32].sum() == 255 * 3  # top padding black, middle white


def test_model_input_shape_and_dtype():
    x = to_model_input(_textured(), 96)
    assert x.shape == (3, 96, 96) and x.dtype == np.float32


def test_load_image_from_bytes_applies_exif_rotation():
    img = Image.fromarray(np.zeros((20, 40, 3), np.uint8))
    exif = img.getexif()
    exif[0x0112] = 6  # orientation: rotate 90 CW on display
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    arr = load_image(buf.getvalue())
    assert arr.shape == (40, 20, 3)
