"""Post-hoc calibration of the RUL uncertainty (reviewer feedback, Dec 2026).

Two problems were found in the raw model uncertainty:

1. The 90 % prediction intervals were too narrow (GRU test coverage 0.86 instead of 0.90).
2. The failure probability P(RUL <= 30) that drives the alerts had never been validated.

Both are fixed with one calibrated standard deviation per model, fitted ONLY on the
validation engines (never on test):

    sigma_cal = k * max(sigma_raw, 1)

* `k` (prob_std_scale) is chosen to minimise the log loss of
  P(RUL <= 30) = Phi((30 - mu) / sigma_cal) on the validation engines.
* `q` (conformal_q) is the split-conformal quantile of the normalised residuals
  |y - mu| / sigma_cal on the validation engines, with the finite-sample correction
  ceil((n + 1)(1 - alpha)) / n. The interval is mu +/- q * sigma_cal.

Because both use the same sigma_cal, the interval, the reported std and the failure
probability tell one consistent story. The fitted numbers live in artifacts/calibration.json
(written by evaluation/calibrate_uncertainty.py). If that file is missing the raw model
output is returned unchanged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CALIBRATION_PATH = PROJECT_ROOT / "artifacts" / "calibration.json"
RUL_CAP = 125.0
STD_FLOOR = 1.0
ALPHA = 0.10
HORIZON = 30.0

_cache: dict | None = None


def load(path: Path | str = CALIBRATION_PATH) -> dict:
    """Calibration table {model_name: {...}}; empty dict when the file does not exist."""
    global _cache
    path = Path(path)
    if path == CALIBRATION_PATH and _cache is not None:
        return _cache
    table = json.loads(path.read_text(encoding="utf-8")).get("models", {}) if path.is_file() else {}
    if path == CALIBRATION_PATH:
        _cache = table
    return table


def reset_cache() -> None:
    global _cache
    _cache = None


def calibrated_sigma(rul_std, prob_std_scale: float = 1.0):
    return prob_std_scale * np.maximum(np.asarray(rul_std, dtype=float), STD_FLOOR)


def apply(out: dict, model_name: str, table: dict | None = None) -> dict:
    """Return a copy of a predict_with_uncertainty() result with calibrated std and interval.

    `rul_std_raw` keeps the uncalibrated value (MC-dropout std, or the quantile-derived std
    for XGBoost) so it can still be inspected.
    """
    table = load() if table is None else table
    params = table.get(model_name)
    result = dict(out)
    if not params:
        result["calibrated"] = False
        return result
    mean = np.asarray(out["rul_mean"], dtype=float)
    sigma = calibrated_sigma(out["rul_std"], params["prob_std_scale"])
    q = params.get("conformal_q")
    result["rul_std_raw"] = out["rul_std"]
    result["rul_std"] = sigma
    if q is not None:  # conformal interval; q = None keeps the model's own interval (XGBoost quantile models)
        result["rul_lower"] = np.clip(mean - q * sigma, 0.0, RUL_CAP)
        result["rul_upper"] = np.clip(mean + q * sigma, 0.0, RUL_CAP)
    result["calibrated"] = True
    return result


# ------------------------------------------------------------------------------ fitting
def _norm_cdf(x):
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def failure_probability(mu, sigma, horizon: float = HORIZON):
    return np.clip(_norm_cdf((horizon - np.asarray(mu, dtype=float)) / np.asarray(sigma, dtype=float)), 0.0, 1.0)


def log_loss(y, p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(y, p):
    return float(np.mean((np.asarray(p) - np.asarray(y)) ** 2))


def fit_prob_std_scale(y_true, mu, rul_std, horizon: float = HORIZON) -> float:
    """Grid search (log space) for the std multiplier that minimises validation log loss."""
    labels = (np.asarray(y_true) <= horizon).astype(float)
    grid = np.exp(np.linspace(np.log(0.25), np.log(8.0), 141))
    losses = [log_loss(labels, failure_probability(mu, calibrated_sigma(rul_std, k), horizon)) for k in grid]
    return float(grid[int(np.argmin(losses))])


def fit_conformal_q(y_true, mu, sigma, alpha: float = ALPHA) -> float:
    scores = np.abs(np.asarray(y_true, dtype=float) - np.asarray(mu, dtype=float)) / np.asarray(sigma, dtype=float)
    n = len(scores)
    level = min(math.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def reliability_table(y_true, p, bins: int = 10, horizon: float = HORIZON) -> list[dict]:
    """Mean predicted probability vs observed frequency of RUL <= horizon, per probability bin."""
    labels = (np.asarray(y_true) <= horizon).astype(float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    rows = []
    for i in range(bins):
        mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < bins - 1 else (p <= edges[i + 1]))
        if mask.any():
            rows.append({"bin": f"{edges[i]:.1f}-{edges[i + 1]:.1f}", "count": int(mask.sum()),
                         "mean_predicted": round(float(p[mask].mean()), 4),
                         "observed_rate": round(float(labels[mask].mean()), 4)})
    return rows


def expected_calibration_error(y_true, p, bins: int = 10, horizon: float = HORIZON) -> float:
    rows = reliability_table(y_true, p, bins, horizon)
    n = sum(r["count"] for r in rows)
    return float(sum(r["count"] * abs(r["mean_predicted"] - r["observed_rate"]) for r in rows) / max(n, 1))
