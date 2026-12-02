
"""Single-prediction SHAP explanation for the XGBoost RUL model."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from src.config import MODELS_DIR, DATA_DIR
from src.features import model_feature_columns

MODEL_PATH = MODELS_DIR / "xgboost_rul_point.json"
FEATURE_NAMES_PATH = MODELS_DIR / "feature_names.json"

# Engineered-feature suffixes that are folded back into their sensor.
SUFFIXES = ("_rolling_mean", "_rolling_std", "_ewma")

_state = {}


def sensor_of(feature_name):
    """sensor_9_rolling_std -> sensor_9 (raw features keep their own name)."""
    for suffix in SUFFIXES:
        if feature_name.endswith(suffix):
            return feature_name[:-len(suffix)]

    return feature_name


def _load_feature_names():
    """Feature names in model order: saved list first, processed CSV header as fallback."""
    if FEATURE_NAMES_PATH.exists():
        return json.loads(FEATURE_NAMES_PATH.read_text(encoding="utf-8"))

    import pandas as pd

    train_path = DATA_DIR / "train_processed.csv"

    if not train_path.exists():
        raise FileNotFoundError(
            f"Neither {FEATURE_NAMES_PATH} nor {train_path} exists."
        )

    return model_feature_columns(pd.read_csv(train_path, nrows=1).columns.tolist())


def _get_state():
    """Load the model lazily so importing this module never touches the disk."""
    if not _state:
        import xgboost as xgb

        model = xgb.XGBRegressor()
        model.load_model(str(MODEL_PATH))
        booster = model.get_booster()

        names = _load_feature_names()

        if booster.num_features() != len(names):
            raise ValueError("Model and feature names have different dimensions.")

        _state["booster"] = booster
        _state["names"] = names

    return _state


def get_feature_names():
    return list(_get_state()["names"])


def explain_prediction(features, top_n=3):
    import xgboost as xgb

    state = _get_state()
    booster = state["booster"]
    feature_names = state["names"]

    features = np.asarray(features, dtype=np.float32).reshape(-1)

    if len(features) != len(feature_names):
        raise ValueError(
            f"Expected {len(feature_names)} features, got {len(features)}"
        )

    if not np.isfinite(features).all():
        raise ValueError("Features contain NaN or infinite values.")

    dmatrix = xgb.DMatrix(
        features.reshape(1, -1),
        feature_names=feature_names
    )

    contributions = booster.predict(dmatrix, pred_contribs=True)[0]

    shap_values = contributions[:-1]
    base_value = float(contributions[-1])
    prediction = float(booster.predict(dmatrix)[0])

    grouped = {}

    for name, value in zip(feature_names, shap_values):
        sensor_name = sensor_of(name)

        grouped[sensor_name] = grouped.get(sensor_name, 0.0) + float(value)

    ranked = sorted(
        grouped.items(),
        key=lambda item: abs(item[1]),
        reverse=True
    )[:top_n]

    return {
        "prediction": prediction,
        "base_value": base_value,
        "top_sensors": [
            {"sensor": name, "shap_value": value}
            for name, value in ranked
        ]
    }
