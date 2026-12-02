"""Tests for the latency benchmark helpers and for loading the shipped XGBoost bundle (no PyTorch needed)."""
import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from benchmark_latency import (REQUIRED_ROWS, benchmark_sequence_model, benchmark_xgboost,  # noqa: E402
                               load_raw_window, summarize, time_calls)
from models.rul import XGBoostRULModel  # noqa: E402
from serving import load_artifacts  # noqa: E402


class FakeSequenceTrainer:
    """Stands in for SequenceRULTrainer so the DL branch can be tested without PyTorch."""

    def __init__(self):
        self.calls = []

    def predict_with_uncertainty(self, X, n_samples=None):
        self.calls.append((X.shape, n_samples))
        return {"rul_mean": np.zeros(len(X))}


@pytest.fixture(scope="module")
def artifacts():
    return load_artifacts()


def test_shipped_xgboost_bundle_loads_from_manifest_after_clone():
    manifest = PROJECT_ROOT / "models" / "xgboost_rul.json"
    assert manifest.is_file()
    model = XGBoostRULModel.load(str(manifest))
    X = np.full((3, 62), 0.5, dtype=np.float32)
    result = model.predict_with_uncertainty(X)
    assert result["rul_mean"].shape == (3,)
    assert (result["rul_lower"] <= result["rul_upper"]).all()


def test_summarize_and_time_calls():
    samples = time_calls(lambda: None, runs=7, warmup=2)
    assert len(samples) == 7 and all(value >= 0 for value in samples)
    stats = summarize([1.0, 2.0, 3.0, 4.0, 100.0])
    assert stats["median_ms"] == 3.0 and stats["max_ms"] == 100.0 and stats["p95_ms"] > stats["median_ms"]


def test_raw_window_has_the_59_cycles_the_sequence_models_need():
    window = load_raw_window()
    assert len(window) == REQUIRED_ROWS == 59
    assert window["cycle"].is_monotonic_increasing


def test_sequence_benchmark_feeds_one_30x62_sequence_to_the_model(artifacts):
    trainer = FakeSequenceTrainer()
    result = benchmark_sequence_model(trainer, load_raw_window(), artifacts, mc_samples=7, runs=2, warmup=1,
                                      label="gru")
    assert result["mc_samples"] == 7 and result["total"]["mean_ms"] >= 0
    assert trainer.calls and all(shape == (1, 30, 62) and n == 7 for shape, n in trainer.calls)


def test_xgboost_benchmark_runs_on_the_shipped_bundle(artifacts):
    model = XGBoostRULModel.load(str(PROJECT_ROOT / "models" / "xgboost_rul.json"))
    result = benchmark_xgboost(model, load_raw_window(), artifacts, runs=3, warmup=1)
    assert result["name"] == "xgboost" and result["total"]["mean_ms"] > 0
