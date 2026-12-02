import sys
import threading
import time
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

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
    def __init__(self, models_dir, artifacts_dir, default_model="gru"):
        self.models_dir = Path(models_dir)
        self.artifacts = load_artifacts(artifacts_dir)
        self.default_model = default_model
        self._models = {}
        self._lock = threading.Lock()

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

    def get(self, name):
        with self._lock:
            if name not in self._models:
                self._models[name] = self._load(name)
            return self._models[name]

    def loaded(self):
        return sorted(self._models)

    def warm_up(self):
        try:
            self.get(self.default_model)
            return True
        except ModelUnavailable:
            return False

    def predict(self, window, name=None):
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
            sequence = raw_window_to_sequence(window, self.artifacts, seq_len=SEQ_LEN, window_size=WINDOW)
            with entry["lock"]:
                out = entry["model"].predict_with_uncertainty(sequence[None, ...])
            cycles = SEQUENCE_ROWS
        latency_ms = (time.perf_counter() - started) * 1000.0
        result = {key: float(np.asarray(out[key]).reshape(-1)[0]) for key in ("rul_mean", "rul_std", "rul_lower", "rul_upper")}
        result["rul_lower"] = min(result["rul_lower"], result["rul_mean"])
        result["rul_upper"] = max(result["rul_upper"], result["rul_mean"])
        result["latency_ms"] = round(latency_ms, 2)
        result["cycles_used"] = cycles
        result["out_of_training_range"] = out_of_training_range(window, self.artifacts)
        return result


__all__ = ["ALLOWED_CHANNELS", "ModelService", "ModelUnavailable", "ContractError", "required_channels", "required_rows",
           "validate_readings", "MODEL_FILES"]
