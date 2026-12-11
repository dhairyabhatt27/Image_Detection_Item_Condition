"""Zero-shot baseline with CLIP: works on day one, before any photos are labeled.

CLIP compares an image with text descriptions. For each label we write a few prompts for
"yes" and a few for "no"; the label probability is the share of CLIP's softmax that goes
to the "yes" prompts. It is rough (expect many REVIEW verdicts) but useful to try the
pipeline, demo the app flow, and pre-sort photos before human labeling.

Needs the `transformers` package and downloads the CLIP weights (~600 MB) on first use.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from .config import DEFAULTS
from .decision import specs_from_dicts
from .predictor import BasePredictor

DEFAULT_MODEL = "openai/clip-vit-base-patch32"

PROMPTS: dict[str, dict[str, list[str]]] = {
    "sealed": {
        "yes": [
            "a photo of a food delivery package closed and sealed with tape",
            "a food container with its lid closed and a tamper-proof seal sticker",
            "a sealed food delivery bag that has not been opened",
        ],
        "no": [
            "a photo of an open food container with the lid off",
            "a food delivery package with a torn or broken seal",
            "an opened food delivery bag",
        ],
    },
    "leak": {
        "yes": [
            "a food package leaking liquid",
            "a food delivery bag with oil or gravy stains on it",
            "a wet food parcel with spilled sauce",
        ],
        "no": [
            "a clean and dry food delivery package",
            "a spotless food parcel with no stains",
        ],
    },
    "damaged": {
        "yes": [
            "a crushed food delivery box",
            "a torn and damaged food package",
            "a dented and squashed food container",
        ],
        "no": [
            "an undamaged food delivery box in perfect condition",
            "a neat, intact food package",
        ],
    },
}


class ZeroShotPredictor(BasePredictor):
    def __init__(self, labels: Sequence[dict[str, Any]] | None = None, prompts: dict | None = None,
                 model_name: str = DEFAULT_MODEL, device: str | None = None,
                 margin: float = 0.2, check_photo_quality: bool = True):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        specs = specs_from_dicts(labels or DEFAULTS["labels"])
        self.prompts = prompts or PROMPTS
        missing = [s.name for s in specs if s.name not in self.prompts]
        if missing:
            raise ValueError(f"No zero-shot prompts for labels {missing}; pass prompts=...")
        super().__init__(specs, {s.name: 0.5 for s in specs}, margin, DEFAULTS["quality"], check_photo_quality)

        self._torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_name)

        # One flat prompt list; remember which slice belongs to which label and side.
        self._texts: list[str] = []
        self._slices: list[tuple[slice, slice]] = []
        for s in specs:
            yes, no = self.prompts[s.name]["yes"], self.prompts[s.name]["no"]
            a = len(self._texts)
            self._texts += yes + no
            self._slices.append((slice(a, a + len(yes)), slice(a + len(yes), a + len(yes) + len(no))))

    def predict_probs(self, images: Sequence[np.ndarray]) -> np.ndarray:
        torch = self._torch
        inputs = self.processor(text=self._texts, images=list(images), return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = self.model(**inputs).logits_per_image.float()  # (N images, N texts)
        out = np.zeros((len(images), len(self.specs)), dtype=np.float32)
        for j, (yes, no) in enumerate(self._slices):
            group = torch.cat([logits[:, yes], logits[:, no]], dim=1).softmax(dim=1)
            out[:, j] = group[:, : yes.stop - yes.start].sum(dim=1).cpu().numpy()
        return out
