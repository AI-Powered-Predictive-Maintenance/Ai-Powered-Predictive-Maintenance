import numpy as np
import pytest

from src.ae_metrics import anomaly_metrics, met_target, select_threshold


def _data():
    rng = np.random.default_rng(1)
    y = np.r_[np.zeros(400), np.ones(100)].astype(int)
    scores = np.r_[rng.normal(0, 1, 400), rng.normal(3, 1, 100)]
    return y, scores


def test_select_threshold_meets_precision_floor():
    y, scores = _data()
    threshold, precision, recall = select_threshold(y, scores)

    assert threshold is not None and precision >= 0.80 and 0 < recall <= 1


def test_select_threshold_none_when_impossible():
    y = np.array([0, 1, 0, 1])
    scores = np.array([0.9, 0.1, 0.8, 0.2])  # inverted scores
    threshold, precision, recall = select_threshold(y, scores)

    assert threshold is None and precision is None and recall == 0.0


def test_metrics_use_the_given_threshold_only():
    y, scores = _data()
    low = anomaly_metrics(y, scores, threshold=-10)   # everything flagged
    high = anomaly_metrics(y, scores, threshold=10)   # nothing flagged

    assert low["Recall"] == 1.0 and high["Recall"] == 0.0
    assert low["PR_AUC"] == high["PR_AUC"]            # ranking metric ignores threshold
    assert low["Threshold"] == -10


def test_single_class_rejected():
    with pytest.raises(ValueError):
        anomaly_metrics([0, 0, 0], [0.1, 0.2, 0.3], 0.1)


def test_met_target_is_honest():
    assert met_target(0.549)["Met?"] == "No"
    assert met_target(0.549)["actual"] == 0.549
    assert met_target(0.85)["Met?"] == "Yes"
