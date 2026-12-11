"""Train the item-condition model.

    python -m itemcheck.train --config configs/default.yaml

Outputs in ``train.output_dir``: best.pt (model + tuned thresholds), metrics.json,
history.csv, splits.csv and the resolved config.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from . import __version__
from .config import load_config
from .data import ItemDataset, assign_splits, label_counts, pos_weights, read_labels_csv, write_splits
from .decision import specs_from_dicts, specs_to_dicts
from .metrics import build_report, collect_predictions, format_report, to_problem_space, tune_threshold
from .model import build_model, model_norm, save_checkpoint, set_backbone_trainable


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def masked_bce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, pos_weight: torch.Tensor) -> torch.Tensor:
    """BCE that ignores unknown labels (mask == 0)."""
    loss = nn.functional.binary_cross_entropy_with_logits(logits.float(), target, pos_weight=pos_weight, reduction="none")
    return (loss * mask).sum() / mask.sum().clamp(min=1.0)


def _loader(ds, batch_size: int, shuffle: bool, num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=shuffle and len(ds) > batch_size,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
    )


def _evaluate_loss(model, loader, device, pos_weight, amp: bool) -> float:
    model.eval()
    total, count = 0.0, 0.0
    with torch.no_grad():
        for x, y, m in loader:
            x, y, m = x.to(device), y.to(device), m.to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            total += masked_bce(logits, y, m, pos_weight).item() * m.sum().item()
            count += m.sum().item()
    return total / max(count, 1.0)


def train(cfg: dict[str, Any], device: str | None = None) -> Path:
    tcfg, dcfg, mcfg = cfg["train"], cfg["data"], cfg["model"]
    seed_everything(int(tcfg["seed"]))
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(tcfg["amp"]) and dev.type == "cuda"
    specs = specs_from_dicts(cfg["labels"])
    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- data
    records = read_labels_csv(dcfg["labels_csv"], specs)
    splits = assign_splits(records, float(dcfg["val_fraction"]), float(dcfg["test_fraction"]), int(tcfg["seed"]))
    if not splits["train"]:
        raise ValueError("No training images. Add more labeled photos.")
    if not splits["val"]:
        raise ValueError("No validation images. Add more labeled photos or set a 'split' column.")
    write_splits(splits, specs, out_dir / "splits.csv")
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"[data] train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    for name, c in label_counts(splits["train"], specs).items():
        print(f"[data]   train {name:<10} yes={c['yes']:<5} no={c['no']:<5} unknown={c['unknown']}")

    # ---- model
    model = build_model(mcfg["name"], len(specs), pretrained=bool(mcfg["pretrained"])).to(dev)
    mean, std = model_norm(model)
    size = int(mcfg["img_size"])
    nw = int(dcfg["num_workers"])
    bs = int(tcfg["batch_size"])
    train_dl = _loader(ItemDataset(splits["train"], dcfg["image_root"], size, True, mean, std), bs, True, nw, dev)
    val_dl = _loader(ItemDataset(splits["val"], dcfg["image_root"], size, False, mean, std), bs, False, nw, dev)
    test_dl = _loader(ItemDataset(splits["test"], dcfg["image_root"], size, False, mean, std), bs, False, nw, dev) if splits["test"] else None

    pw = torch.tensor(pos_weights(splits["train"], len(specs)), device=dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    epochs = int(tcfg["epochs"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    meta: dict[str, Any] = {
        "itemcheck_version": __version__,
        "model_name": mcfg["name"],
        "img_size": size,
        "mean": list(mean),
        "std": list(std),
        "labels": specs_to_dicts(specs),
        "thresholds": {s.name: float(cfg["decision"]["default_threshold"]) for s in specs},
        "uncertainty_margin": float(cfg["decision"]["uncertainty_margin"]),
        "quality": dict(cfg["quality"]),
    }

    # ---- training loop
    best_loss, best_epoch, bad_epochs = float("inf"), -1, 0
    history: list[dict[str, Any]] = []
    freeze_epochs = int(tcfg["freeze_backbone_epochs"])
    patience = int(tcfg["early_stopping_patience"])
    best_path = out_dir / "best.pt"
    print(f"[train] device={dev} amp={amp} model={mcfg['name']} pretrained={mcfg['pretrained']} img_size={size}")
    for epoch in range(epochs):
        set_backbone_trainable(model, epoch >= freeze_epochs)
        model.train()
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for x, y, m in train_dl:
            x, y, m = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = masked_bce(logits, y, m, pw)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            run_loss += loss.item() * x.size(0)
            seen += x.size(0)
        scheduler.step()
        train_loss = run_loss / max(seen, 1)
        val_loss = _evaluate_loss(model, val_dl, dev, pw, amp)
        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            save_checkpoint(best_path, model, {**meta, "epoch": epoch, "val_loss": val_loss})
        else:
            bad_epochs += 1
        history.append({"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
                        "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)})
        print(f"[train] epoch {epoch + 1:>3}/{epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f}"
              f" {'*' if improved else ' '} ({time.time() - t0:.1f}s)")
        if bad_epochs >= patience:
            print(f"[train] early stop: no improvement for {patience} epochs")
            break

    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    # ---- tune thresholds on validation, then report on val and test
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True)["state_dict"])
    model.to(dev)
    probs, targets, masks = collect_predictions(model, val_dl, dev, amp)
    pp, pt = to_problem_space(probs, targets, specs)
    tuning = {}
    target_recall = float(cfg["decision"]["target_problem_recall"])
    for j, s in enumerate(specs):
        known = masks[:, j] > 0
        th, how = tune_threshold(pp[known, j], pt[known, j], target_recall, float(cfg["decision"]["default_threshold"]))
        meta["thresholds"][s.name] = th
        tuning[s.name] = {"threshold": th, "how": how}
    meta.update({"epoch": best_epoch, "val_loss": best_loss, "trained_at": datetime.now(timezone.utc).isoformat()})
    save_checkpoint(best_path, model, meta)

    results: dict[str, Any] = {"best_epoch": best_epoch + 1, "best_val_loss": best_loss, "threshold_tuning": tuning}
    results["val"] = build_report(probs, targets, masks, specs, meta["thresholds"])
    print("\n[val] (thresholds were tuned on this set, so it is optimistic)")
    print(format_report(results["val"]))
    if test_dl is not None:
        tp, tt, tm = collect_predictions(model, test_dl, dev, amp)
        results["test"] = build_report(tp, tt, tm, specs, meta["thresholds"])
        print("\n[test] (held out: the honest estimate)")
        print(format_report(results["test"]))
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[done] model saved to {best_path}")
    return best_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train the item-condition model.")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--labels-csv", help="override data.labels_csv")
    p.add_argument("--image-root", help="override data.image_root")
    p.add_argument("--output-dir", help="override train.output_dir")
    p.add_argument("--model", help="override model.name (any timm model)")
    p.add_argument("--img-size", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--num-workers", type=int)
    p.add_argument("--no-pretrained", action="store_true", help="random init (no weight download)")
    p.add_argument("--device", help="cuda, cpu, cuda:1 ...")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    a = parse_args(argv)
    cfg = load_config(a.config)
    for value, section, key in [
        (a.labels_csv, "data", "labels_csv"), (a.image_root, "data", "image_root"),
        (a.output_dir, "train", "output_dir"), (a.model, "model", "name"), (a.img_size, "model", "img_size"),
        (a.epochs, "train", "epochs"), (a.batch_size, "train", "batch_size"), (a.lr, "train", "lr"),
        (a.num_workers, "data", "num_workers"),
    ]:
        if value is not None:
            cfg[section][key] = value
    if a.no_pretrained:
        cfg["model"]["pretrained"] = False
    train(cfg, a.device)


if __name__ == "__main__":
    main()
