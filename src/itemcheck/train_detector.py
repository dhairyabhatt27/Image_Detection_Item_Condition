"""Train the package detector (finds each item in a multi-item photo).

    python -m itemcheck.train_detector --boxes-csv data/boxes.csv --image-root data/box_images --output-dir runs/detector

Outputs detector.pt and detector_metrics.json in the output folder. Use it with
``python -m itemcheck.predict --model runs/v1/best.pt --detector runs/detector/detector.pt photo.jpg``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Sequence

import torch
from torch.utils.data import DataLoader

from .detect import BoxDataset, build_detector, collate, evaluate_detector, read_boxes_csv, save_detector, split_images
from .train import seed_everything


def train_detector(boxes_csv: str, image_root: str, output_dir: str, epochs: int = 20, batch_size: int = 4,
                   lr: float = 2e-4, pretrained: bool = True, min_size: int = 512, max_size: int = 1024,
                   val_fraction: float = 0.2, score_threshold: float = 0.5, seed: int = 42,
                   num_workers: int = 0, device: str | None = None) -> Path:
    seed_everything(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    boxes = read_boxes_csv(boxes_csv)
    train_imgs, val_imgs = split_images(list(boxes), val_fraction, seed)
    if not train_imgs or not val_imgs:
        raise ValueError("Need at least 2 labeled images (some for training, some for validation)")
    n_boxes = sum(len(boxes[i]) for i in train_imgs)
    print(f"[detector] train images={len(train_imgs)} (boxes={n_boxes}) val images={len(val_imgs)} device={dev}")

    train_dl = DataLoader(BoxDataset(boxes, train_imgs, image_root, True), batch_size=batch_size, shuffle=True,
                          collate_fn=collate, num_workers=num_workers)
    val_dl = DataLoader(BoxDataset(boxes, val_imgs, image_root, False), batch_size=batch_size, shuffle=False,
                        collate_fn=collate, num_workers=num_workers)

    model = build_detector(pretrained, min_size, max_size).to(dev)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    meta = {"min_size": min_size, "max_size": max_size, "score_threshold": score_threshold, "pretrained": pretrained}

    best_f1, best_path, history = -1.0, out / "detector.pt", []
    for epoch in range(epochs):
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for images, targets in train_dl:
            images = [im.to(dev) for im in images]
            targets = [{k: v.to(dev) for k, v in t.items()} for t in targets]
            losses = model(images, targets)
            loss = sum(losses.values())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            optimizer.step()
            total += loss.item()
            n += 1
        scheduler.step()
        m = evaluate_detector(model, val_dl, dev, score_threshold)
        f1 = 2 * m["precision"] * m["recall"] / (m["precision"] + m["recall"]) if m["precision"] + m["recall"] else 0.0
        improved = f1 > best_f1
        if improved:
            best_f1 = f1
            save_detector(best_path, model, {**meta, "epoch": epoch, "val": m})
        history.append({"epoch": epoch + 1, "loss": round(total / max(n, 1), 4), **m})
        print(f"[detector] epoch {epoch + 1:>3}/{epochs} loss={total / max(n, 1):.4f} "
              f"val precision={m['precision']:.3f} recall={m['recall']:.3f} {'*' if improved else ' '} ({time.time() - t0:.1f}s)")

    (out / "detector_metrics.json").write_text(json.dumps({"best_f1": best_f1, "history": history}, indent=2), encoding="utf-8")
    print(f"[detector] best val F1={best_f1:.3f}; saved {best_path}")
    return best_path


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Train the package detector for multi-item photos.")
    p.add_argument("--boxes-csv", required=True)
    p.add_argument("--image-root", required=True)
    p.add_argument("--output-dir", default="runs/detector")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--min-size", type=int, default=512, help="shorter image side used by the detector")
    p.add_argument("--max-size", type=int, default=1024)
    p.add_argument("--score-threshold", type=float, default=0.5)
    p.add_argument("--no-pretrained", action="store_true", help="random init (no COCO weight download)")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device")
    a = p.parse_args(argv)
    train_detector(a.boxes_csv, a.image_root, a.output_dir, a.epochs, a.batch_size, a.lr, not a.no_pretrained,
                   a.min_size, a.max_size, score_threshold=a.score_threshold, num_workers=a.num_workers, device=a.device)


if __name__ == "__main__":
    main()
