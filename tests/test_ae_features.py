import numpy as np
import pytest

from ae_features import (
    ae_feature_columns,
    build_ae_features,
    clean_rows,
    normalize_score,
)
from helpers import SENSORS, make_processed
from src.features import WINDOW, compute_window_features


def test_engineered_set_is_three_features_per_sensor():
    data = make_processed()
    _, columns = build_ae_features(data)

    assert len(columns) == 3 * len(SENSORS)
    assert not any(c.startswith("setting_") for c in columns)
    assert all(c.endswith(("_rolling_mean", "_rolling_std", "_ewma")) for c in columns)


def test_all_set_matches_rul_model_input():
    data = make_processed()
    _, columns = build_ae_features(data, feature_set="all")

    assert columns[:2] == ["setting_1", "setting_2"]
    assert len(columns) == 2 + len(SENSORS) + 3 * len(SENSORS)


def test_unknown_feature_set_rejected():
    with pytest.raises(ValueError):
        ae_feature_columns(["sensor_2"], "nope")


def test_features_depend_only_on_last_window():
    """The backend only keeps the last WINDOW readings: results must be identical."""
    data = make_processed(n_units=1, n_cycles=WINDOW + 25)
    featured, columns = build_ae_features(data)

    last = featured.iloc[-1]
    tail = data.tail(WINDOW)
    online = compute_window_features(tail, SENSORS, WINDOW)

    for column in columns:
        assert last[column] == pytest.approx(online[column], rel=1e-9, abs=1e-9)


def test_engines_do_not_leak_into_each_other():
    data = make_processed(n_units=2)
    both, columns = build_ae_features(data)
    alone, _ = build_ae_features(data[data["unit_id"] == 2])

    left = both[both["unit_id"] == 2][columns].reset_index(drop=True)
    right = alone[columns].reset_index(drop=True)

    np.testing.assert_allclose(left.to_numpy(), right.to_numpy())


def test_clean_rows_drops_non_finite():
    data = make_processed(n_units=1, n_cycles=40)
    featured, columns = build_ae_features(data)
    featured.loc[3, columns[0]] = np.inf
    featured.loc[4, columns[1]] = np.nan

    assert len(clean_rows(featured, columns)) == len(featured) - 2


def test_normalized_score_range_and_threshold_midpoint():
    scores = np.array([0.0, 0.01, 0.164, 1.0, 1e6])
    normalized = normalize_score(scores, threshold=0.164)

    assert normalized.min() >= 0.0 and normalized.max() < 1.0
    assert normalized[2] == pytest.approx(0.5)
    assert np.all(np.diff(normalized) > 0)  # monotonic: ranking metrics unchanged


def test_normalize_rejects_bad_threshold():
    with pytest.raises(ValueError):
        normalize_score([0.1], threshold=0.0)
