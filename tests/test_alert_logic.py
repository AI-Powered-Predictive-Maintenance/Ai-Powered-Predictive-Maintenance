"""TC-05 (severity classifier) and the alert life cycle - pure logic, no framework needed."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from alert_logic import (ALLOWED_TRANSITIONS, DEFAULT_THRESHOLDS, can_transition, classify, failure_probability,  # noqa: E402
                         metric_severity, next_alert_needed, validate_threshold)


def test_tc05_low_rul_is_critical():
    assert classify({"rul": 20.0, "failure_probability": 0.1}, DEFAULT_THRESHOLDS) == "critical"


def test_tc05_mid_rul_is_warning():
    assert classify({"rul": 50.0, "failure_probability": 0.1}, DEFAULT_THRESHOLDS) == "warning"


def test_tc05_healthy_is_normal():
    assert classify({"rul": 120.0, "failure_probability": 0.01, "anomaly_score": 0.1}, DEFAULT_THRESHOLDS) == "normal"


def test_tc05_worst_metric_wins():
    values = {"rul": 120.0, "failure_probability": 0.7, "anomaly_score": 0.7}
    assert classify(values, DEFAULT_THRESHOLDS) == "critical"


def test_missing_anomaly_score_is_ignored():
    assert metric_severity("anomaly_score", None, 0.6, 0.85) == "normal"


def test_thresholds_are_inclusive():
    assert metric_severity("rul", 30, 60, 30) == "critical"
    assert metric_severity("rul", 60, 60, 30) == "warning"
    assert metric_severity("failure_probability", 0.6, 0.3, 0.6) == "critical"


def test_failure_probability_is_monotonic_and_bounded():
    values = [failure_probability(rul, 8.0) for rul in (5, 30, 60, 125)]
    assert values == sorted(values, reverse=True)
    assert all(0.0 <= v <= 1.0 for v in values)
    assert failure_probability(30, 8.0) == pytest.approx(0.5)


def test_validate_threshold_rejects_bad_limits():
    validate_threshold("rul", 60, 30)
    validate_threshold("failure_probability", 0.3, 0.6)
    for metric, w, c in (("rul", 30, 60), ("rul", 200, 30), ("failure_probability", 0.6, 0.3),
                         ("failure_probability", 0.3, 1.5), ("anomaly_score", float("nan"), 0.8), ("pressure", 1, 2)):
        with pytest.raises(ValueError):
            validate_threshold(metric, w, c)


def test_alert_lifecycle_matches_state_diagram():
    assert can_transition("new", "acknowledged") and can_transition("new", "escalated")
    assert can_transition("acknowledged", "escalated") and can_transition("acknowledged", "closed")
    assert can_transition("escalated", "closed")
    assert not can_transition("new", "closed")          # a repair needs an acknowledged / escalated alert
    assert not can_transition("closed", "new")
    assert not ALLOWED_TRANSITIONS["closed"]


def test_alert_only_when_severity_rises():
    assert next_alert_needed("normal", "warning")
    assert next_alert_needed("warning", "critical")
    assert not next_alert_needed("critical", "critical")
    assert not next_alert_needed("critical", "warning")
    assert not next_alert_needed("normal", "normal")
