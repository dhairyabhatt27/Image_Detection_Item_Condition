"""Evaluate a trained checkpoint on a labeled set and plot confusion matrices.

    # held-out test split of a training run (uses splits.csv next to the checkpoint)
    python -m itemcheck.evaluate --checkpoint runs/exp/best.pt --split test

    # a completely new labeled set, e.g. photos from a new city or phone model
    python -m itemcheck.evaluate --checkpoint runs/exp/best.pt --labels-csv data/new.csv --image-root data/new_images
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ItemDataset, read_labels_csv
from .decision import specs_from_dicts
from .metrics import build_report, collect_predictions, format_report
from .model import load_checkpoint


def plot_confusion(report: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(report["labels"])
    fig, axes = plt.subplots(1, len(names), figsize=(3.6 * len(names), 3.4))
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, names):
        m = report["labels"][name]
        cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, str(v), ha="center", va="center", color="white" if v > cm.max() / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1], ["fine", "problem"])
        ax.set_yticks([0, 1], ["fine", "problem"])
        ax.set_xlabel("predicted")
        ax.set_ylabel("actual")
        ax.set_title(f"{name}  (thr {m['threshold']:.2f})")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Evaluate a trained item-condition model.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"],
                   help="which split of the run's splits.csv to use (ignored with --labels-csv)")
    p.add_argument("--labels-csv", help="evaluate on this CSV instead of the run's splits")
    p.add_argument("--image-root", help="image folder for --labels-csv (default: from the run's config.yaml)")
    p.add_argument("--out", help="output folder (default: next to the checkpoint)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device")
    a = p.parse_args(argv)

    ckpt = Path(a.checkpoint)
    run_dir = ckpt.parent
    device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, meta = load_checkpoint(ckpt, device)
    specs = specs_from_dicts(meta["labels"])

    image_root = a.image_root
    if image_root is None:
        cfg_path = run_dir / "config.yaml"
        if not cfg_path.exists():
            raise SystemExit("Pass --image-root (no config.yaml next to the checkpoint)")
        from .config import load_config
        image_root = load_config(cfg_path)["data"]["image_root"]

    if a.labels_csv:
        records, tag = read_labels_csv(a.labels_csv, specs), Path(a.labels_csv).stem
    else:
        records = read_labels_csv(run_dir / "splits.csv", specs)
        if a.split != "all":
            records = [r for r in records if r.split == a.split]
        tag = a.split
    if not records:
        raise SystemExit(f"No records for split {a.split!r}")

    ds = ItemDataset(records, image_root, meta["img_size"], False, meta["mean"], meta["std"])
    dl = DataLoader(ds, batch_size=a.batch_size, shuffle=False)
    probs, targets, masks = collect_predictions(model, dl, device)
    report = build_report(probs, targets, masks, specs, meta["thresholds"])

    out = Path(a.out) if a.out else run_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / f"eval_{tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_confusion(report, out / f"confusion_{tag}.png")
    print(f"[{tag}] {len(records)} images")
    print(format_report(report))
    print(f"\nSaved {out / f'eval_{tag}.json'} and {out / f'confusion_{tag}.png'}")


if __name__ == "__main__":
    main()
