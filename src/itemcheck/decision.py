"""Turning model probabilities into per-item and per-order verdicts.

Every label is a yes/no question (sealed? leaking? damaged?). Internally each one is
converted to a *problem probability*: the probability that this label means something is
wrong with the item. Thresholds are always on that problem probability, so the logic is
the same for "sealed" (bad when absent) and "leak" (bad when present).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Sequence

# Item verdicts
OK = "OK"            # deliverable
REVIEW = "REVIEW"    # model is unsure: rider / support should look at it
REJECT = "REJECT"    # a problem was detected with confidence
RETAKE = "RETAKE"    # the photo is too poor to judge: take it again

# Order verdicts
DELIVERABLE = "DELIVERABLE"
NEEDS_REVIEW = "NEEDS_REVIEW"
FLAGGED = "FLAGGED"


@dataclass(frozen=True)
class LabelSpec:
    name: str
    good_when: str  # "present" or "absent"
    problem: str    # human-readable reason shown when this label signals a problem

    def __post_init__(self) -> None:
        if self.good_when not in ("present", "absent"):
            raise ValueError(f"Label {self.name!r}: good_when must be 'present' or 'absent'")

    def problem_prob(self, p: float) -> float:
        """Probability that this label indicates a problem, given P(label is true)."""
        return 1.0 - p if self.good_when == "present" else p

    def problem_target(self, y: float) -> float:
        """Ground-truth 'is a problem' (0/1) from the raw label value (0/1)."""
        return 1.0 - y if self.good_when == "present" else y


def specs_from_dicts(items: Iterable[dict[str, Any]]) -> list[LabelSpec]:
    specs = [LabelSpec(name=d["name"], good_when=d["good_when"], problem=d.get("problem", d["name"])) for d in items]
    names = [s.name for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate label names: {names}")
    if not specs:
        raise ValueError("At least one label is required")
    return specs


def specs_to_dicts(specs: Sequence[LabelSpec]) -> list[dict[str, str]]:
    return [asdict(s) for s in specs]


def item_verdict(
    probs: Sequence[float],
    specs: Sequence[LabelSpec],
    thresholds: dict[str, float],
    margin: float,
    quality: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the result for one item from its label probabilities (P(label is true)).

    ``margin`` is relative: a problem probability counts as "unsure" when it lies within
    ``margin`` x (distance from the threshold to 0) below the threshold, or within
    ``margin`` x (distance to 1) above it. With threshold 0.5 and margin 0.3 that is
    0.35-0.65; with threshold 0.95 it is 0.665-0.965, so a confident zone always remains.
    """
    if len(probs) != len(specs):
        raise ValueError(f"Got {len(probs)} probabilities for {len(specs)} labels")

    checks: dict[str, Any] = {}
    problems: list[str] = []
    unsure: list[str] = []
    problem_probs: list[float] = []
    for spec, p in zip(specs, probs):
        p = float(p)
        pp = spec.problem_prob(p)
        t = float(thresholds.get(spec.name, 0.5))
        if t - margin * t <= pp < t + margin * (1.0 - t):
            status = "unsure"
            unsure.append(f"Not sure: {spec.problem.lower()}")
        elif pp >= t:
            status = "problem"
            problems.append(spec.problem)
        else:
            status = "ok"
        problem_probs.append(pp)
        checks[spec.name] = {
            "probability": round(p, 4),
            "problem_probability": round(pp, 4),
            "threshold": round(t, 4),
            "status": status,
        }

    if quality is not None and not quality.get("ok", True):
        verdict, reasons = RETAKE, list(quality.get("issues", [])) or ["Photo quality too low"]
        confidence = None
    elif problems:
        verdict, reasons = REJECT, problems + unsure
        confidence = max(pp for pp, s in zip(problem_probs, specs) if checks[s.name]["status"] == "problem")
    elif unsure:
        verdict, reasons = REVIEW, unsure
        confidence = None
    else:
        verdict, reasons = OK, []
        confidence = min(1.0 - pp for pp in problem_probs)

    result: dict[str, Any] = {
        "verdict": verdict,
        "deliverable": verdict == OK,
        "confidence": None if confidence is None else round(float(confidence), 4),
        "reasons": reasons,
        "checks": checks,
    }
    if quality is not None:
        result["quality"] = quality
    return result


def order_verdict(items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Combine item results into one verdict for the whole order."""
    if not items:
        raise ValueError("An order needs at least one item photo")
    counts = {v: 0 for v in (OK, REVIEW, REJECT, RETAKE)}
    for it in items:
        counts[it["verdict"]] += 1
    if counts[REJECT]:
        verdict = FLAGGED
    elif counts[REVIEW] or counts[RETAKE]:
        verdict = NEEDS_REVIEW
    else:
        verdict = DELIVERABLE
    return {
        "order_verdict": verdict,
        "deliverable": verdict == DELIVERABLE,
        "summary": {"total": len(items), **{k.lower(): v for k, v in counts.items()}},
        "items": list(items),
    }
