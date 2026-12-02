import pytest

from shap_predict import SUFFIXES, sensor_of


@pytest.mark.parametrize("name, expected", [
    ("sensor_9", "sensor_9"),
    ("sensor_9_rolling_mean", "sensor_9"),
    ("sensor_9_rolling_std", "sensor_9"),
    ("sensor_9_ewma", "sensor_9"),
    ("setting_1", "setting_1"),
])
def test_sensor_of(name, expected):
    assert sensor_of(name) == expected


def test_rolling_std_suffix_is_handled():
    assert "_rolling_std" in SUFFIXES


def test_explain_prediction_never_returns_engineered_names():
    pytest.importorskip("xgboost")
    import numpy as np
    from shap_predict import explain_prediction, get_feature_names

    names = get_feature_names()
    rng = np.random.default_rng(0)

    for _ in range(10):
        result = explain_prediction(rng.normal(size=len(names)), top_n=5)
        for item in result["top_sensors"]:
            assert not item["sensor"].endswith(("_rolling_mean", "_rolling_std", "_ewma"))
