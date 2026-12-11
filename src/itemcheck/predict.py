"""Check one order's item photos from the command line.

    python -m itemcheck.predict --model runs/exp/best.pt photos/order_42/
    python -m itemcheck.predict --model runs/exp/model.onnx item1.jpg item2.jpg
    python -m itemcheck.predict --zero-shot item1.jpg          # no trained model needed
    python -m itemcheck.predict --model runs/exp/best.pt --detector runs/detector/detector.pt all_items.jpg
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def expand_inputs(inputs: Sequence[str]) -> list[Path]:
    """Files as given; folders expanded to the images inside them (sorted)."""
    paths: list[Path] = []
    for raw in inputs:
        p = Path(raw)
        if p.is_dir():
            paths += sorted(q for q in p.iterdir() if q.suffix.lower() in IMAGE_EXTS)
        elif p.exists():
            paths.append(p)
        else:
            raise FileNotFoundError(f"No such file or folder: {p}")
    if not paths:
        raise ValueError("No images found")
    return paths


def _summary(result: dict) -> str:
    lines = [f"ORDER: {result['order_verdict']}  ({result['summary']})"]
    for it in result["items"]:
        conf = "" if it["confidence"] is None else f" {it['confidence']:.0%}"
        reasons = f"  - {'; '.join(it['reasons'])}" if it["reasons"] else ""
        lines.append(f"  {it['verdict']:<7}{conf:>5}  {it['image']}{reasons}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Check delivery item photos.")
    p.add_argument("images", nargs="+", help="image files and/or folders (one order)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--model", help="trained .pt checkpoint or exported .onnx")
    src.add_argument("--zero-shot", action="store_true", help="use the CLIP baseline (no training)")
    p.add_argument("--detector", help="detector.pt: find several items per photo and check each one")
    p.add_argument("--device")
    p.add_argument("--no-quality-check", action="store_true")
    p.add_argument("--json", action="store_true", help="print the full JSON result")
    p.add_argument("--out", help="also write the JSON result to this file")
    a = p.parse_args(argv)

    paths = expand_inputs(a.images)
    if a.zero_shot:
        from .zero_shot import ZeroShotPredictor
        predictor = ZeroShotPredictor(device=a.device, check_photo_quality=not a.no_quality_check)
    else:
        from .predictor import load_predictor
        predictor = load_predictor(a.model, device=a.device, check_photo_quality=not a.no_quality_check)
    if a.detector:
        from .detect import MultiItemChecker, PackageDetector
        predictor = MultiItemChecker(PackageDetector(a.detector, device=a.device), predictor)

    result = predictor.check_order([str(x) for x in paths])
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2) if a.json else _summary(result))
    sys.exit(0)


if __name__ == "__main__":
    main()
