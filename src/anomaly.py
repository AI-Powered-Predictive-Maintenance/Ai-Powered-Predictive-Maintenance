"""Serve the Autoencoder anomaly score (FR-AI-03) from raw sensor cycles.

Before this module the API always returned `anomaly_score: null`. It now loads the
artifacts written by anomaly_detection/train_autoencoder.py and evaluate_ae_validation.py
(results/autoencoder/: autoencoder.pt, config.json, feature_names.json) and scores the latest
cycle of a machine with the SAME features used in training (src/features.py, project scaler).

Score returned to the API / UI = mse / (mse + threshold), in [0, 1). The operating threshold
selected on the validation engines maps to exactly 0.5.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

try:  # imported as a package (e.g. src.anomaly)
    from .config import AE_DIR
    from .features import WINDOW, compute_window_features, get_sensor_columns
except ImportError:  # executed with src/ on sys.path
    from config import AE_DIR
    from features import WINDOW, compute_window_features, get_sensor_columns


class AnomalyScorer:
    def __init__(self, model_dir: Path | str = AE_DIR):
        import torch
        import sys

        model_dir = Path(model_dir)
        ae_dir = Path(__file__).resolve().parent.parent / "anomaly_detection"
        if str(ae_dir) not in sys.path:
            sys.path.insert(0, str(ae_dir))
        from autoencoder import Autoencoder

        self.config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        self.features = json.loads((model_dir / "feature_names.json").read_text(encoding="utf-8"))
        self.window = int(self.config.get("window", WINDOW))
        self.threshold = float(self.config["threshold"])
        self.model = Autoencoder(input_dim=self.config["input_dim"], latent_dim=self.config["latent_dim"])
        self.model.load_state_dict(torch.load(model_dir / "autoencoder.pt", map_location="cpu", weights_only=True))
        self.model.eval()
        self._torch = torch
        self._lock = threading.Lock()

    @classmethod
    def try_load(cls, model_dir: Path | str = AE_DIR):
        """Scorer, or None when the autoencoder has not been trained yet."""
        model_dir = Path(model_dir)
        needed = ("autoencoder.pt", "config.json", "feature_names.json")
        if not all((model_dir / name).is_file() for name in needed):
            return None
        try:
            return cls(model_dir)
        except Exception:  # noqa: BLE001 - missing torch or incompatible file: serve without anomaly score
            return None

    def vector_from_scaled(self, scaled_frame) -> np.ndarray:
        """Feature vector of the LAST row of a scaled frame (rows oldest -> newest)."""
        tail = scaled_frame.tail(self.window)
        row = tail.iloc[-1]
        values = dict(compute_window_features(tail, get_sensor_columns(tail), self.window))
        for column in tail.columns:
            values.setdefault(column, float(row[column]))
        return np.asarray([values[name] for name in self.features], dtype=np.float32)

    def score_vectors(self, X: np.ndarray) -> np.ndarray:
        """Normalised score in [0, 1) for each row of X."""
        with self._lock, self._torch.no_grad():
            mse = self.model.anomaly_score(self._torch.tensor(np.asarray(X, dtype=np.float32))).numpy()
        return mse / (mse + self.threshold)

    def score_raw_window(self, window, artifacts) -> float:
        """Score the latest cycle of a raw (unscaled) wide frame, one row per cycle."""
        import pandas as pd

        columns = artifacts["remaining_scale_columns"]
        tail = window.tail(self.window)
        scaled = pd.DataFrame(artifacts["scaler"].transform(tail[columns].astype("float64")), columns=columns)
        return float(self.score_vectors(self.vector_from_scaled(scaled)[None, :])[0])
