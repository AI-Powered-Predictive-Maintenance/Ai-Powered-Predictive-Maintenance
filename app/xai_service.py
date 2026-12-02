"""SHAP / LIME service for GET /predictions/{id}/explanation (FR-UI-02).

Explains the XGBoost baseline (exact TreeSHAP; SHAP on the GRU is too slow for an interactive
request). Needs xgboost, shap and data/features/train_features.csv (created by src/features.py).
"""
from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.serving import raw_window_to_features  # noqa: E402

from .errors import ApiError  # noqa: E402
from .model_service import WINDOW  # noqa: E402

_LOCK = threading.Lock()


def build_vector(frame, service) -> np.ndarray:
    order = service.artifacts["model_feature_columns"]
    vector = raw_window_to_features(frame, service.artifacts, min_rows=WINDOW)
    return np.asarray([vector[c] for c in order], dtype="float32")


def get_explainer(app, service):
    with _LOCK:
        explainer = getattr(app.state, "explainer", None)
        if explainer is not None:
            return explainer
        order = service.artifacts["model_feature_columns"]
        background_path = PROJECT_ROOT / "data" / "features" / "train_features.csv"
        if not background_path.is_file():
            raise ApiError("MODEL_UNAVAILABLE", "XAI background data missing: run python src/features.py", 503)
        try:
            from xai.explainer import RULExplainer
            model = service.get("xgboost")["model"]
        except Exception as exc:  # noqa: BLE001 - missing xgboost / shap / model file
            raise ApiError("MODEL_UNAVAILABLE", f"explainer unavailable: {exc}", 503)
        background = pd.read_csv(background_path, usecols=order)[order].to_numpy(dtype="float32")
        app.state.explainer = RULExplainer(model.point_model, order, background)
        return app.state.explainer
