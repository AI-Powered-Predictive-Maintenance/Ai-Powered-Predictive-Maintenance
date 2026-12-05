import json
<<<<<<< HEAD
import logging
=======
>>>>>>> origin/main
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

AE_DIR = Path(__file__).resolve().parent.parent / "results" / "autoencoder"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import calibration  # noqa: E402
from serving import (  # noqa: E402
    ALLOWED_CHANNELS,
    ContractError,
    load_artifacts,
    out_of_training_range,
    raw_window_to_features,
    raw_window_to_sequence,
    required_channels,
    validate_readings,
)

SEQ_LEN = 30
WINDOW = 30
SEQUENCE_ROWS = SEQ_LEN + WINDOW - 1
MODEL_FILES = {
    "xgboost": "xgboost_rul.json",
    "lstm": "lstm_rul.pt",
    "gru": "gru_rul.pt",
    "cnn1d": "cnn1d_rul.pt",
}


class ModelUnavailable(Exception):
    pass


def required_rows(model_name):
    return WINDOW if model_name == "xgboost" else SEQUENCE_ROWS


class ModelService:
    def __init__(self, models_dir, artifacts_dir, default_model="gru", ae_dir=AE_DIR):
        self.models_dir = Path(models_dir)
        self.artifacts = load_artifacts(artifacts_dir)
        self.default_model = default_model
        self.ae_dir = Path(ae_dir)
        self._models = {}
        self._lock = threading.Lock()
        self._ae = None
        self._ae_lock = threading.Lock()
        self._ae_loaded_attempted = False

    def available(self):
        return [name for name, file in MODEL_FILES.items() if (self.models_dir / file).is_file()]

    def _load(self, name):
        if name not in MODEL_FILES:
            raise ModelUnavailable(f"unknown model {name!r}; choose one of {sorted(MODEL_FILES)}")
        path = self.models_dir / MODEL_FILES[name]
        if not path.is_file():
            raise ModelUnavailable(f"model file {path.name} not found; run `python src/train.py`")
        try:
            if name == "xgboost":
                from models.rul import XGBoostRULModel
                return {"model": XGBoostRULModel.load(str(path)), "lock": threading.Lock()}
            from models.rul import SequenceRULTrainer
            return {"model": SequenceRULTrainer.load(str(path)), "lock": threading.Lock()}
        except ImportError as exc:
            raise ModelUnavailable(f"dependency missing for {name}: {exc}") from exc

    def _load_autoencoder(self):
        weights_path = self.ae_dir / "autoencoder.pt"
        config_path = self.ae_dir / "config.json"
        features_path = self.ae_dir / "feature_names.json"
        if not (weights_path.is_file() and config_path.is_file() and features_path.is_file()):
            return None

        from anomaly_detection.autoencoder import Autoencoder

        with open(config_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
        with open(features_path, "r", encoding="utf-8") as f:
            feature_names = json.load(f)

        input_dim = int(cfg.get("input_dim", len(feature_names)))
        latent_dim = int(cfg.get("latent_dim", 16))
        threshold = float(cfg.get("threshold", 0.0008096845704130828))

        ae = Autoencoder(input_dim=input_dim, latent_dim=latent_dim)
        state_dict = torch.load(weights_path, map_location="cpu")
        ae.load_state_dict(state_dict)
        ae.eval()

        return {
            "model": ae,
            "feature_names": feature_names,
            "threshold": threshold,
            "lock": threading.Lock(),
        }

    def get_autoencoder(self):
        with self._ae_lock:
            if not self._ae_loaded_attempted:
                self._ae_loaded_attempted = True
                try:
                    self._ae = self._load_autoencoder()
                except Exception:
                    self._ae = None
            return self._ae

    def _compute_anomaly_score(self, window):
        ae_entry = self.get_autoencoder()
        if ae_entry is None:
            return None
        try:
            vector = raw_window_to_features(window, self.artifacts, min_rows=WINDOW)
            ae_features = ae_entry["feature_names"]
<<<<<<< HEAD
            missing = [col for col in ae_features if col not in vector]
            if missing:  # never score with silently zero-filled features
                raise KeyError(f"autoencoder features missing from the serving recipe: {missing[:5]}")
            row = [float(vector[col]) for col in ae_features]
=======
            row = [float(vector.get(col, 0.0)) for col in ae_features]
>>>>>>> origin/main
            x = torch.tensor([row], dtype=torch.float32)
            with ae_entry["lock"], torch.no_grad():
                norm_score = ae_entry["model"].normalized_score(x, ae_entry["threshold"])
                score_val = float(norm_score.reshape(-1)[0].item())
            return max(0.0, min(1.0, score_val))
<<<<<<< HEAD
        except Exception as exc:  # an anomaly problem must not block the RUL prediction, but it must be visible
            logging.getLogger(__name__).warning("anomaly score unavailable: %s", exc)
=======
        except Exception:
>>>>>>> origin/main
            return None

    def get(self, name):
        with self._lock:
            if name not in self._models:
                self._models[name] = self._load(name)
            return self._models[name]

    def loaded(self):
        return sorted(self._models)

    def warm_up(self):
        self.get_autoencoder()
        try:
            self.get(self.default_model)
            return True
        except ModelUnavailable:
            return False

    def predict(self, window, name=None, full_history=False):
        """Predict RUL (+ calibrated uncertainty and anomaly score) for one machine.

        `full_history=True` means `window` holds every stored cycle of the machine (the API asked
        for more rows than exist). Sequence models can then predict engines with 30-58 cycles the
        same way offline training and the test RMSE do (see serving.raw_window_to_sequence).
        """
        name = name or self.default_model
        entry = self.get(name)
        started = time.perf_counter()
        if name == "xgboost":
            vector = raw_window_to_features(window, self.artifacts, min_rows=WINDOW)
            order = self.artifacts["model_feature_columns"]
            batch = np.asarray([[vector[c] for c in order]], dtype=np.float32)
            with entry["lock"]:
                out = entry["model"].predict_with_uncertainty(batch)
            cycles = WINDOW
        else:
            sequence = raw_window_to_sequence(window, self.artifacts, seq_len=SEQ_LEN, window_size=WINDOW,
                                              full_history=full_history)
            with entry["lock"]:
                out = entry["model"].predict_with_uncertainty(sequence[None, ...])
            cycles = min(len(window), SEQUENCE_ROWS)
        out = calibration.apply(out, name)
        latency_ms = (time.perf_counter() - started) * 1000.0
        result = {key: float(np.asarray(out[key]).reshape(-1)[0]) for key in ("rul_mean", "rul_std", "rul_lower", "rul_upper")}
        result["rul_lower"] = min(result["rul_lower"], result["rul_mean"])
        result["rul_upper"] = max(result["rul_upper"], result["rul_mean"])
        if "rul_std_raw" in out:
            result["rul_std_raw"] = float(np.asarray(out["rul_std_raw"]).reshape(-1)[0])
        result["calibrated"] = bool(out.get("calibrated", False))
        result["short_history"] = bool(name != "xgboost" and len(window) < SEQUENCE_ROWS)
        result["latency_ms"] = round(latency_ms, 2)
        result["cycles_used"] = cycles
        result["out_of_training_range"] = out_of_training_range(window, self.artifacts)
        anomaly_score = self._compute_anomaly_score(window)
        result["anomaly_score"] = round(anomaly_score, 4) if anomaly_score is not None else None
        return result


__all__ = [
    "ALLOWED_CHANNELS",
    "ModelService",
    "ModelUnavailable",
    "ContractError",
    "required_channels",
    "required_rows",
    "validate_readings",
    "MODEL_FILES",
]