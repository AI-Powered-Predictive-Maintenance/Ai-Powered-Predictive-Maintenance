"""Explanation service for GET /predictions/{id}/explanation (FR-UI-02).

* method=ig (default for GRU predictions): Integrated Gradients on the GRU itself, so the
  explanation is about the model whose RUL the user sees.
* method=shap / lime: exact TreeSHAP / LIME on the XGBoost baseline (labelled as such).

Needs data/features/train_features.csv (created by src/features.py) for the background /
baseline statistics.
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

from src.serving import raw_window_to_features, raw_window_to_sequence  # noqa: E402

from .errors import ApiError  # noqa: E402
from .model_service import SEQ_LEN, WINDOW  # noqa: E402

_LOCK = threading.Lock()


def build_vector(frame, service) -> np.ndarray:
    order = service.artifacts["model_feature_columns"]
    vector = raw_window_to_features(frame, service.artifacts, min_rows=WINDOW)
    return np.asarray([vector[c] for c in order], dtype="float32")


def build_sequence(frame, service, full_history=False) -> np.ndarray:
    return raw_window_to_sequence(frame, service.artifacts, seq_len=SEQ_LEN, window_size=WINDOW, full_history=full_history)


def _background_path():
    path = PROJECT_ROOT / "data" / "features" / "train_features.csv"
    if not path.is_file():
        raise ApiError("MODEL_UNAVAILABLE", "XAI background data missing: run python src/features.py", 503)
    return path


def get_ig_explainer(app, service, model_name):
    with _LOCK:
        cache = getattr(app.state, "ig_explainers", None)
        if cache is None:
            cache = app.state.ig_explainers = {}
        if model_name in cache:
            return cache[model_name]
        order = service.artifacts["model_feature_columns"]
        try:
            from xai.explainer import SequenceIGExplainer
            trainer = service.get(model_name)["model"]
        except Exception as exc:  # noqa: BLE001 - missing torch / model file
            raise ApiError("MODEL_UNAVAILABLE", f"explainer unavailable: {exc}", 503)
        means = pd.read_csv(_background_path(), usecols=order)[order].mean().to_numpy(dtype="float32")
        cache[model_name] = SequenceIGExplainer(trainer.model, order, means, seq_len=SEQ_LEN)
        return cache[model_name]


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
