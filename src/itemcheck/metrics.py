"""Metrics and threshold tuning, all in 'problem' terms (positive class = something is wrong)."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from .decision import LabelSpec


@torch.no_grad()
def collect_predictions(model, loader, device, amp: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the model over a loader; returns probs, targets, masks, each (N, L)."""
    model.eval()
    probs, targets, masks = [], [], []
    use_amp = amp and torch.device(device).type == "cuda"
    for x, y, m in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits = model(x)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        targets.append(y.numpy())
        masks.append(m.numpy())
    if not probs:
        empty = np.zeros((0, 0), dtype=np.float32)
        return empty, empty, empty
    return np.concatenate(probs), np.concatenate(targets), np.concatenate(masks)


def to_problem_space(probs: np.ndarray, targets: np.ndarray, specs: Sequence[LabelSpec]) -> tuple[np.ndarray, np.ndarray]:
    """Convert P(label) and label targets into P(problem) and problem targets."""
    pp = probs.copy()
    pt = targets.copy()
    for j, s in enumerate(specs):
        if s.good_when == "present":
            pp[:, j] = 1.0 - probs[:, j]
            pt[:, j] = 1.0 - targets[:, j]
    return pp, pt


def binary_metrics(scores: np.ndarray, targets: np.ndarray, threshold: float) -> dict[str, Any]:
    pred = scores >= threshold
    t = targets >= 0.5
    tp = int(np.sum(pred & t))
    fp = int(np.sum(pred & ~t))
    fn = int(np.sum(~pred & t))
    tn = int(np.sum(~pred & ~t))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n = len(scores)
    auc = None
    if 0 < t.sum() < n:
        auc = float(roc_auc_score(t.astype(int), scores))
    return {
        "n": n,
        "problems_in_data": int(t.sum()),
        "threshold": round(float(threshold), 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),          # share of real problems caught
        "f1": round(f1, 4),
        "accuracy": round((tp + tn) / n, 4) if n else 0.0,
        "false_alarm_rate": round(fp / (fp + tn), 4) if fp + tn else 0.0,
        "auc": None if auc is None else round(auc, 4),
    }


def tune_threshold(scores: np.ndarray, targets: np.ndarray, target_recall: float, default: float = 0.5) -> tuple[float, str]:
    """Pick a problem threshold.

    Prefer the highest threshold (fewest false alarms) that still catches ``target_recall``
    of the real problems; if none does, take the threshold with the best F1.
    """
    t = targets >= 0.5
    if t.sum() == 0 or t.sum() == len(t):
        return default, "kept default (validation set has only one class)"
    candidates = np.round(np.arange(0.05, 0.96, 0.01), 2)
    best_recall_t = None
    for th in candidates:  # ascending; keep the last (highest) one that meets the recall target
        m = binary_metrics(scores, targets, th)
        if m["recall"] >= target_recall:
            best_recall_t = float(th)
    if best_recall_t is not None:
        return best_recall_t, f"highest threshold with recall >= {target_recall}"
    f1s = [binary_metrics(scores, targets, th)["f1"] for th in candidates]
    return float(candidates[int(np.argmax(f1s))]), f"recall target {target_recall} not reachable; best F1"


def build_report(probs: np.ndarray, targets: np.ndarray, masks: np.ndarray,
                 specs: Sequence[LabelSpec], thresholds: dict[str, float]) -> dict[str, Any]:
    """Per-label metrics plus whole-item metrics (item is fine only if every label is fine)."""
    report: dict[str, Any] = {"labels": {}}
    if len(probs) == 0:
        report["item"] = {"n": 0}
        return report
    pp, pt = to_problem_space(probs, targets, specs)
    for j, s in enumerate(specs):
        known = masks[:, j] > 0
        report["labels"][s.name] = binary_metrics(pp[known, j], pt[known, j], thresholds.get(s.name, 0.5))

    fully = masks.min(axis=1) > 0
    if fully.any():
        th = np.array([thresholds.get(s.name, 0.5) for s in specs])
        pred_bad = (pp[fully] >= th).any(axis=1)
        true_bad = (pt[fully] >= 0.5).any(axis=1)
        m = binary_metrics(pred_bad.astype(float), true_bad.astype(float), 0.5)
        m.pop("auc", None)
        m.pop("threshold", None)
        report["item"] = {
            **m,
            "missed_bad_items": m["fn"],   # bad item judged deliverable: the costly error
            "false_alarms": m["fp"],       # good item flagged
        }
    else:
        report["item"] = {"n": 0, "note": "no rows with every label known"}
    return report


def format_report(report: dict[str, Any]) -> str:
    lines = [f"{'label':<12}{'n':>6}{'problems':>10}{'thresh':>8}{'recall':>8}{'precision':>11}{'false_alarm':>13}{'auc':>7}"]
    for name, m in report["labels"].items():
        auc = "-" if m.get("auc") is None else f"{m['auc']:.3f}"
        lines.append(f"{name:<12}{m['n']:>6}{m['problems_in_data']:>10}{m['threshold']:>8.2f}{m['recall']:>8.3f}"
                     f"{m['precision']:>11.3f}{m['false_alarm_rate']:>13.3f}{auc:>7}")
    it = report.get("item", {})
    if it.get("n"):
        lines.append(f"whole item: n={it['n']} accuracy={it['accuracy']:.3f} bad caught={it['recall']:.3f} "
                     f"missed bad={it['missed_bad_items']} false alarms={it['false_alarms']}")
    return "\n".join(lines)
