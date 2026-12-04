"""Uncertainty calibration (reviewer feedback: validate P(RUL<=30) and calibrate the 90 % interval)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import calibration as cal  # noqa: E402


def _sample(n=4000, seed=0, true_sd=10.0, reported_sd=5.0):
    rng = np.random.default_rng(seed)
    mu = rng.uniform(0, 125, n)
    y = mu + rng.normal(0, true_sd, n)
    return y, mu, np.full(n, reported_sd)


def test_conformal_q_gives_the_target_coverage_on_new_data():
    y, mu, sd = _sample(seed=1)
    q = cal.fit_conformal_q(y, mu, sd)
    y2, mu2, sd2 = _sample(seed=2)
    coverage = np.mean(np.abs(y2 - mu2) <= q * sd2)
    assert 0.88 <= coverage <= 0.92


def test_conformal_q_uses_the_finite_sample_quantile():
    scores = np.arange(1, 10, dtype=float)          # 9 residuals, all with std 1
    q = cal.fit_conformal_q(scores, np.zeros(9), np.ones(9))
    assert q == 9.0                                  # ceil((9+1)*0.9)/9 = 1.0 -> the largest score


def test_std_scale_corrects_an_overconfident_model():
    y, mu, sd = _sample(true_sd=10.0, reported_sd=5.0)
    k = cal.fit_prob_std_scale(y, mu, sd)
    assert 1.6 <= k <= 2.5                           # true spread is 2x the reported std


def test_probability_scores():
    y = np.array([10.0, 50.0, 20.0, 100.0])
    p = np.array([1.0, 0.0, 1.0, 0.0])
    labels = (y <= cal.HORIZON).astype(float)
    assert cal.brier(labels, p) == 0.0
    assert cal.brier(labels, 1 - p) == 1.0
    assert cal.expected_calibration_error(y, p) == pytest.approx(0.0)


def test_failure_probability_is_monotone_in_rul():
    p = cal.failure_probability(np.array([10.0, 30.0, 60.0]), np.array([5.0, 5.0, 5.0]))
    assert p[0] > p[1] > p[2]
    assert p[1] == pytest.approx(0.5)


def test_apply_without_an_entry_leaves_the_output_unchanged():
    out = {"rul_mean": np.array([50.0]), "rul_std": np.array([4.0]),
           "rul_lower": np.array([45.0]), "rul_upper": np.array([55.0])}
    res = cal.apply(out, "lstm", table={})
    assert res["calibrated"] is False and res["rul_lower"][0] == 45.0


def test_apply_conformal_interval_and_clipping():
    out = {"rul_mean": np.array([5.0, 120.0]), "rul_std": np.array([0.2, 4.0]),
           "rul_lower": np.array([0.0, 0.0]), "rul_upper": np.array([0.0, 0.0])}
    table = {"gru": {"prob_std_scale": 2.0, "conformal_q": 1.5}}
    res = cal.apply(out, "gru", table=table)
    assert res["rul_std"].tolist() == [2.0, 8.0]           # std floor 1, then x2
    assert res["rul_lower"].tolist() == [2.0, 108.0]
    assert res["rul_upper"].tolist() == [8.0, cal.RUL_CAP]   # clipped at the cap
    assert res["rul_std_raw"].tolist() == [0.2, 4.0]


def test_apply_with_null_q_keeps_the_model_interval():
    out = {"rul_mean": np.array([50.0]), "rul_std": np.array([4.0]),
           "rul_lower": np.array([30.0]), "rul_upper": np.array([70.0])}
    res = cal.apply(out, "xgboost", table={"xgboost": {"prob_std_scale": 1.5, "conformal_q": None}})
    assert res["rul_lower"][0] == 30.0 and res["rul_upper"][0] == 70.0
    assert res["rul_std"][0] == pytest.approx(6.0)


def test_shipped_table_is_valid():
    if not cal.CALIBRATION_PATH.is_file():
        pytest.skip("artifacts/calibration.json not built")
    table = json.loads(cal.CALIBRATION_PATH.read_text())["models"]
    gru = table["gru"]
    assert "cross-validated" in gru["fitted_on"]
    assert 0 < gru["prob_std_scale"] < 10 and 1 < gru["conformal_q"] < 4
