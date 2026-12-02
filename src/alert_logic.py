"""Alert logic shared by the FastAPI backend and the Streamlit local backend (FR-AI-05, FR-UI-03).

Pure Python (standard library only) so it is easy to test and has no framework dependency.
Single source of truth for: failure probability, severity classification, threshold
validation and the alert life cycle (Stage 4, section 3.7: New -> Acknowledged -> Escalated -> Closed).
"""
from __future__ import annotations

import math

ANOMALY_RUL = 30        # RUL <= 30 cycles is the anomaly label (Stage 3 / 4)
RUL_CAP = 125

SEVERITIES = ("normal", "warning", "critical")
SEVERITY_RANK = {name: rank for rank, name in enumerate(SEVERITIES)}
METRICS = ("rul", "failure_probability", "anomaly_score")
LOWER_IS_WORSE = frozenset({"rul"})   # for every other metric a higher value is worse

DEFAULT_THRESHOLDS = (
    {"metric": "rul", "warning_value": 60.0, "critical_value": 30.0},
    {"metric": "failure_probability", "warning_value": 0.30, "critical_value": 0.60},
    {"metric": "anomaly_score", "warning_value": 0.60, "critical_value": 0.85},
)

ALERT_STATUSES = ("new", "acknowledged", "escalated", "closed")
ALLOWED_TRANSITIONS = {
    "new": frozenset({"acknowledged", "escalated"}),
    "acknowledged": frozenset({"escalated", "closed"}),
    "escalated": frozenset({"closed"}),
    "closed": frozenset(),
}
ACTION_TYPES = ("inspection", "repair", "replacement", "false_alarm")


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def failure_probability(rul_mean: float, rul_std: float, horizon: float = ANOMALY_RUL) -> float:
    """P(true RUL <= horizon), assuming RUL ~ N(mean, std) from Monte-Carlo dropout."""
    std = max(float(rul_std), 1.0)
    return float(min(max(_norm_cdf((horizon - float(rul_mean)) / std), 0.0), 1.0))


def metric_severity(metric: str, value, warning: float, critical: float) -> str:
    """Severity of ONE metric. A missing value (e.g. no anomaly score yet) is 'normal'."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "normal"
    value = float(value)
    if metric in LOWER_IS_WORSE:
        if value <= critical:
            return "critical"
        return "warning" if value <= warning else "normal"
    if value >= critical:
        return "critical"
    return "warning" if value >= warning else "normal"


def worst(*severities: str) -> str:
    return max(severities, key=SEVERITY_RANK.__getitem__, default="normal")


def classify(values: dict, thresholds) -> str:
    """Overall severity = the worst severity over every configured metric.

    values:     {"rul": 42.0, "failure_probability": 0.4, "anomaly_score": None}
    thresholds: iterable of {"metric", "warning_value", "critical_value"}
    """
    result = "normal"
    for t in thresholds:
        sev = metric_severity(t["metric"], values.get(t["metric"]), t["warning_value"], t["critical_value"])
        result = worst(result, sev)
    return result


def validate_threshold(metric: str, warning: float, critical: float) -> None:
    """Raise ValueError when the limits make no sense for the metric."""
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}")
    w, c = float(warning), float(critical)
    if not (math.isfinite(w) and math.isfinite(c)):
        raise ValueError("limits must be finite numbers")
    if metric in LOWER_IS_WORSE:
        if not (0 <= c < w <= RUL_CAP):
            raise ValueError(f"for {metric}: 0 <= critical < warning <= {RUL_CAP}")
    elif not (0 <= w < c <= 1):
        raise ValueError(f"for {metric}: 0 <= warning < critical <= 1")


def can_transition(current: str, new: str) -> bool:
    return new in ALLOWED_TRANSITIONS.get(current, frozenset())


def next_alert_needed(previous: str, current: str) -> bool:
    """An alert is raised only when severity RISES (normal->warning, warning->critical, ...).

    This avoids one alert per cycle while a machine stays in the same state.
    """
    return SEVERITY_RANK[current] > SEVERITY_RANK[previous] and current != "normal"


def alert_message(machine_label: str, rul: float, rul_low: float, rul_high: float,
                  probability: float, severity: str) -> str:
    return (f"{machine_label}: predicted RUL {rul:.0f} cycles (range {rul_low:.0f}-{rul_high:.0f}), "
            f"failure probability {probability:.0%} -> {severity.upper()}")
