"""Shared feature engineering for the autoencoder.

Uses the project's own feature code (src/features.py): every feature of a row is a
function of the last WINDOW cycles of the same engine, so the backend can rebuild the
exact model input from the API recipe (src.features.compute_window_features /
build_online_features). The processed CSVs are already scaled by the project scaler
(artifacts/scaler.joblib), so the autoencoder does not fit a scaler of its own.
"""
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (  # noqa: E402
    WINDOW,
    create_features,
    engineered_feature_names,
    get_sensor_columns,
    model_feature_columns,
)

FEATURE_SETS = ("engineered", "all")


def ae_feature_columns(base_columns, feature_set="engineered"):
    """Autoencoder input columns.

    engineered: rolling mean / rolling std / EWMA of the sensors only (settings and raw
                readings are left out because they add noise).
    all:        the full 62-column RUL-model input (kept for comparison on validation).
    """
    if feature_set == "engineered":
        sensors = [c for c in base_columns if c.startswith("sensor_")]
        return engineered_feature_names(sensors)

    if feature_set == "all":
        return model_feature_columns(list(base_columns))

    raise ValueError(f"feature_set must be one of {FEATURE_SETS}")


def build_ae_features(data, window=WINDOW, feature_set="engineered"):
    """Return (featured_dataframe, feature_columns) built per engine."""
    columns = ae_feature_columns(
        [c for c in data.columns if not c.endswith(("_rolling_mean", "_rolling_std", "_ewma"))],
        feature_set,
    )
    featured = create_features(data, window=window)
    return featured, columns


def clean_rows(frame, feature_columns):
    """Drop rows with NaN / inf in the feature columns."""
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=feature_columns)


def normalize_score(scores, threshold):
    """Map raw reconstruction MSE to [0, 1): s / (s + threshold).

    Monotonic, so ranking metrics (PR-AUC, ROC-AUC) are unchanged. A score equal to the
    operating threshold maps to exactly 0.5, so the same 0.5 cut-off works everywhere.
    """
    scores = np.asarray(scores, dtype=float)
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    return scores / (scores + threshold)


def normalized_threshold():
    """The operating threshold expressed on the normalized scale."""
    return 0.5
