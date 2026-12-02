"""Measure end-to-end inference latency of the RUL models on this machine.

What is timed (per request, in milliseconds):
  * sequence_build: 59 raw cycles -> (30, 62) model input   (src/serving.py)
  * model:          prediction with uncertainty (XGBoost quantiles, or MC Dropout for GRU/LSTM/1D-CNN)
  * total:          sequence/feature build + model

Run (from the project root):

    python src/benchmark_latency.py                       # XGBoost + GRU, 30 and 10 MC samples
    python src/benchmark_latency.py --models gru lstm cnn1d --mc-samples 30 10 --runs 100
    python src/benchmark_latency.py --out models/latency_report.json

A model is reported as PASS when its p95 total latency is below --target-ms (default 200).
Deep-learning models need PyTorch; without it they are skipped with a message.
"""
from pathlib import Path
import argparse
import json
import platform
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from models.rul import SequenceRULTrainer, XGBoostRULModel  # noqa: E402
from serving import load_artifacts, raw_window_to_features, raw_window_to_sequence  # noqa: E402

RAW_TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test_FD001.txt"
MODELS_DIR = PROJECT_ROOT / "models"
COLUMNS = (["unit_id", "cycle", "setting_1", "setting_2", "setting_3"]
           + [f"sensor_{i}" for i in range(1, 22)])
SEQ_LEN = 30
WINDOW = 30
REQUIRED_ROWS = SEQ_LEN + WINDOW - 1  # 59 raw cycles for the sequence models
DL_FILES = {"gru": "gru_rul.pt", "lstm": "lstm_rul.pt", "cnn1d": "cnn1d_rul.pt"}


def load_raw_window(rows=REQUIRED_ROWS, raw_path=RAW_TEST_PATH):
    """Return the last `rows` raw cycles of the longest test engine (oldest first)."""
    raw = pd.read_csv(raw_path, sep=r"\s+", header=None, names=COLUMNS)
    engine_id = raw.groupby("unit_id")["cycle"].max().idxmax()
    engine = raw[raw["unit_id"] == engine_id].sort_values("cycle")
    if len(engine) < rows:
        raise ValueError(f"engine {engine_id} has only {len(engine)} cycles, need {rows}")
    return engine.tail(rows).reset_index(drop=True)


def time_calls(function, runs, warmup):
    """Call `function()` `warmup + runs` times and return the timed samples in milliseconds."""
    for _ in range(warmup):
        function()
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000.0)
    return samples


def summarize(samples):
    """Mean, median, p95 and max of latency samples (ms)."""
    values = np.asarray(samples, dtype=float)
    return {
        "mean_ms": round(float(values.mean()), 3),
        "median_ms": round(float(np.median(values)), 3),
        "p95_ms": round(float(np.percentile(values, 95)), 3),
        "max_ms": round(float(values.max()), 3),
    }


def benchmark_sequence_model(trainer, window, artifacts, mc_samples, runs, warmup, label):
    """Time build + MC-Dropout prediction for one sequence model and one number of MC samples."""
    sequence = raw_window_to_sequence(window, artifacts, seq_len=SEQ_LEN, window_size=WINDOW)
    batch = sequence[None, :, :]
    build = time_calls(lambda: raw_window_to_sequence(window, artifacts, seq_len=SEQ_LEN, window_size=WINDOW),
                       runs, warmup)
    model = time_calls(lambda: trainer.predict_with_uncertainty(batch, n_samples=mc_samples), runs, warmup)
    total = time_calls(
        lambda: trainer.predict_with_uncertainty(
            raw_window_to_sequence(window, artifacts, seq_len=SEQ_LEN, window_size=WINDOW)[None, :, :],
            n_samples=mc_samples),
        runs, warmup)
    return {"name": label, "mc_samples": mc_samples, "sequence_build": summarize(build),
            "model": summarize(model), "total": summarize(total)}


def benchmark_xgboost(model, window, artifacts, runs, warmup):
    """Time feature build + quantile prediction for the XGBoost bundle (needs only 30 raw cycles)."""
    tail = window.tail(WINDOW)

    def features():
        return np.asarray([list(raw_window_to_features(tail, artifacts).values())], dtype=np.float32)

    vector = features()
    build = time_calls(features, runs, warmup)
    predict = time_calls(lambda: model.predict_with_uncertainty(vector), runs, warmup)
    total = time_calls(lambda: model.predict_with_uncertainty(features()), runs, warmup)
    return {"name": "xgboost", "mc_samples": None, "sequence_build": summarize(build),
            "model": summarize(predict), "total": summarize(total)}


def environment_info():
    """Python, OS, CPU and library versions to quote when reporting the numbers."""
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor() or platform.machine(), "numpy": np.__version__}
    try:
        import os
        info["cpu_count"] = os.cpu_count()
    except Exception:  # pragma: no cover - informational only
        pass
    try:
        import xgboost
        info["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_threads"] = torch.get_num_threads()
        info["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        info["torch"] = "not installed"
    return info


def print_table(results, target_ms):
    """Print one line per model with its p95 total latency and PASS/FAIL against the target."""
    header = f"{'model':<14}{'MC':>4}{'build':>10}{'model':>10}{'total mean':>12}{'total p95':>11}  target {target_ms:g} ms"
    print(header)
    print("-" * len(header))
    for row in results:
        verdict = "PASS" if row["total"]["p95_ms"] < target_ms else "FAIL"
        mc = "-" if row["mc_samples"] is None else str(row["mc_samples"])
        print(f"{row['name']:<14}{mc:>4}{row['sequence_build']['mean_ms']:>10.2f}{row['model']['mean_ms']:>10.2f}"
              f"{row['total']['mean_ms']:>12.2f}{row['total']['p95_ms']:>11.2f}  {verdict}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Benchmark RUL model inference latency")
    parser.add_argument("--models", nargs="+", default=["xgboost", "gru"], choices=["xgboost", *DL_FILES],
                        help="models to benchmark (default: xgboost gru)")
    parser.add_argument("--mc-samples", nargs="+", type=int, default=[30, 10],
                        help="Monte Carlo Dropout sample counts for sequence models (default: 30 10)")
    parser.add_argument("--runs", type=int, default=50, help="timed requests per measurement")
    parser.add_argument("--warmup", type=int, default=5, help="untimed warm-up requests")
    parser.add_argument("--target-ms", type=float, default=200.0, help="latency target (p95, ms)")
    parser.add_argument("--out", type=Path, help="optional JSON file to write the results to")
    return parser.parse_args(argv)


def main(argv=None):
    """Load the models, time them on a real 59-cycle window and print a PASS/FAIL table."""
    args = parse_args(argv)
    artifacts = load_artifacts()
    window = load_raw_window()
    env = environment_info()
    print("Environment:", json.dumps(env))
    results = []
    for name in args.models:
        if name == "xgboost":
            model = XGBoostRULModel.load(str(MODELS_DIR / "xgboost_rul.json"))
            results.append(benchmark_xgboost(model, window, artifacts, args.runs, args.warmup))
            continue
        checkpoint = MODELS_DIR / DL_FILES[name]
        if not checkpoint.is_file():
            print(f"Skipping {name}: {checkpoint} not found")
            continue
        try:
            trainer = SequenceRULTrainer.load(str(checkpoint))
        except ImportError:
            print(f"Skipping {name}: PyTorch is not installed (pip install -r requirements.txt)")
            continue
        for mc in args.mc_samples:
            results.append(benchmark_sequence_model(trainer, window, artifacts, mc, args.runs, args.warmup,
                                                    f"{name}"))
    if not results:
        print("Nothing was benchmarked.")
        return 1
    print()
    print_table(results, args.target_ms)
    if args.out:
        payload = {"environment": env, "runs": args.runs, "target_ms": args.target_ms, "results": results}
        args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print("\nWrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
