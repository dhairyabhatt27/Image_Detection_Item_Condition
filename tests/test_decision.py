import pytest

from itemcheck.config import DEFAULTS
from itemcheck.decision import (DELIVERABLE, FLAGGED, NEEDS_REVIEW, OK, REJECT, RETAKE, REVIEW,
                                item_verdict, order_verdict, specs_from_dicts)

SPECS = specs_from_dicts(DEFAULTS["labels"])  # sealed (good when present), leak, damaged
TH = {"sealed": 0.5, "leak": 0.5, "damaged": 0.5}


def test_good_item_is_ok():
    r = item_verdict([0.98, 0.02, 0.05], SPECS, TH, 0.15)
    assert r["verdict"] == OK and r["deliverable"] and r["reasons"] == []
    assert r["confidence"] == pytest.approx(0.95)


def test_unsealed_is_rejected_with_reason():
    r = item_verdict([0.05, 0.02, 0.02], SPECS, TH, 0.15)
    assert r["verdict"] == REJECT
    assert r["checks"]["sealed"]["status"] == "problem"
    assert any("Seal" in s for s in r["reasons"])


def test_leak_is_rejected():
    r = item_verdict([0.97, 0.9, 0.02], SPECS, TH, 0.15)
    assert r["verdict"] == REJECT and r["checks"]["leak"]["status"] == "problem"


def test_borderline_goes_to_review():
    r = item_verdict([0.97, 0.55, 0.02], SPECS, TH, 0.15)
    assert r["verdict"] == REVIEW and r["confidence"] is None


def test_bad_photo_means_retake_even_if_model_is_happy():
    q = {"ok": False, "issues": ["Image is blurry"], "metrics": {}}
    r = item_verdict([0.99, 0.01, 0.01], SPECS, TH, 0.15, quality=q)
    assert r["verdict"] == RETAKE and r["reasons"] == ["Image is blurry"]


def test_thresholds_are_per_label_problem_probability():
    # P(sealed)=0.7 -> problem prob 0.3; with a strict sealed threshold of 0.2 that is a problem
    r = item_verdict([0.7, 0.0, 0.0], SPECS, {**TH, "sealed": 0.2}, 0.05)
    assert r["verdict"] == REJECT


def test_high_threshold_still_allows_confident_reject():
    # Regression: with threshold 0.95 an absolute +-0.15 band made REJECT impossible.
    th = {**TH, "sealed": 0.95}
    assert item_verdict([0.01, 0.0, 0.0], SPECS, th, 0.3)["verdict"] == REJECT   # problem prob 0.99
    assert item_verdict([0.10, 0.0, 0.0], SPECS, th, 0.3)["verdict"] == REVIEW   # 0.90: unsure
    assert item_verdict([0.50, 0.0, 0.0], SPECS, th, 0.3)["verdict"] == OK       # 0.50: well below


def test_zero_margin_never_reviews():
    assert item_verdict([0.97, 0.51, 0.02], SPECS, TH, 0.0)["verdict"] == REJECT
    assert item_verdict([0.97, 0.49, 0.02], SPECS, TH, 0.0)["verdict"] == OK


def test_order_verdicts():
    ok = {"verdict": OK}
    assert order_verdict([ok, ok])["order_verdict"] == DELIVERABLE
    assert order_verdict([ok, {"verdict": REVIEW}])["order_verdict"] == NEEDS_REVIEW
    assert order_verdict([ok, {"verdict": RETAKE}])["order_verdict"] == NEEDS_REVIEW
    res = order_verdict([{"verdict": RETAKE}, {"verdict": REJECT}])
    assert res["order_verdict"] == FLAGGED and res["summary"]["reject"] == 1
    with pytest.raises(ValueError):
        order_verdict([])


def test_invalid_specs():
    with pytest.raises(ValueError):
        specs_from_dicts([{"name": "x", "good_when": "sometimes"}])
    with pytest.raises(ValueError):
        specs_from_dicts([{"name": "x", "good_when": "absent"}, {"name": "x", "good_when": "absent"}])
