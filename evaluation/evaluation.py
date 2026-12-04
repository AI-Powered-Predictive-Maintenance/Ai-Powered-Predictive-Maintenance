"""Evaluate saved RUL models without retraining."""
import torch
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.alert_logic import ANOMALY_RUL, failure_probability
from src.config import EVALUATION_DIR, MODELS_DIR, processed_path
from src.features import WINDOW, create_features, create_windows
from src.latency import measure_latency
from src.report import AE_KEY, load_report, save_report, write_csv
from src.rul import XGBoostRULModel, SequenceRULTrainer
from src.serving import load_artifacts, raw_window_to_features, raw_window_to_sequence

OUTPUT_DIR = EVALUATION_DIR

# Seed for Monte Carlo Dropout so the intervals (and PI90 metrics) are reproducible.
MC_SEED = 42


def seed_everything(seed=MC_SEED):
    """Fix every RNG that MC Dropout sampling depends on."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seeded_predict(model, X):
    """predict_with_uncertainty with the MC Dropout RNG reset first."""
    seed_everything()
    return model.predict_with_uncertainty(X)


def calculate_calibration(y_true, y_pred, rul_std, horizon=ANOMALY_RUL, n_bins=5):
    """Brier score and reliability curve bins for failure probability P(RUL <= 30)."""
    y_bin = (y_true <= horizon).astype(np.float64)
    probs = np.array(
        [failure_probability(float(m), float(s), horizon=horizon) for m, s in zip(y_pred, rul_std)],
        dtype=np.float64,
    )
    brier = float(np.mean((probs - y_bin) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    reliability = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            reliability.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": int(np.sum(mask)),
                    "mean_pred_prob": round(float(np.mean(probs[mask])), 4),
                    "observed_freq": round(float(np.mean(y_bin[mask])), 4),
                }
            )
    return round(brier, 4), reliability


def calculate_metrics(y_true, predictions):
    """Calculate regression, 90% prediction interval, and failure probability calibration metrics."""

    y_pred = predictions["rul_mean"]
    lower = predictions["rul_lower"]
    upper = predictions["rul_upper"]
    std = predictions.get("rul_std")

    metrics = {
        "RMSE": round(
            float(np.sqrt(mean_squared_error(y_true, y_pred))), 4
        ),
        "MAE": round(
            float(mean_absolute_error(y_true, y_pred)), 4
        ),
        "PI90_Coverage": round(
            float(np.mean((y_true >= lower) & (y_true <= upper))), 4
        ),
        "PI90_Mean_Width": round(
            float(np.mean(upper - lower)), 4
        ),
        "Samples": int(len(y_true)),
    }
    if std is not None:
        brier, reliability = calculate_calibration(y_true, y_pred, std)
        metrics["Brier_Score"] = brier
        metrics["Reliability_Curve"] = reliability
    return metrics


def load_split(name):
    """Load processed data and reproduce the original training windows."""

    data = pd.read_csv(processed_path(name))

    featured = create_features(data, window=WINDOW)

    meta, X, y = create_windows(
        featured,
        window=WINDOW,
        target_column="RUL",
        group_column="unit_id",
    )

    if len(X) == 0:
        raise ValueError(f"No sequences generated for {name}")

    return {
        "processed": data,
        "meta": meta,
        "X": X,
        "y": y.to_numpy(dtype=np.float32),
    }


def _evaluate_short_test_engines(model_name, model, test_processed):
    """Evaluate test engines with fewer than 59 cycles via serving allow_short padding."""
    artifacts = load_artifacts()
    order = artifacts["model_feature_columns"]
    min_dl_rows = 2 * WINDOW - 1  # 59 cycles

    short_X, short_y = [], []
    for _, group in test_processed.groupby("unit_id", sort=False):
        if len(group) < min_dl_rows:
            group_sorted = group.sort_values("cycle")
            short_y.append(float(group_sorted["RUL"].iloc[-1]))
            if model_name == "xgboost":
                vec = raw_window_to_features(group_sorted, artifacts, min_rows=1, window_size=WINDOW)
                short_X.append([vec[col] for col in order])
            else:
                seq = raw_window_to_sequence(
                    group_sorted, artifacts, seq_len=WINDOW, window_size=WINDOW, allow_short=True
                )
                short_X.append(seq)

    if not short_X:
        return None
    X_short = np.asarray(short_X, dtype=np.float32)
    y_short = np.asarray(short_y, dtype=np.float32)
    preds = seeded_predict(model, X_short)
    return calculate_metrics(y_short, preds)


def evaluate_model(model_name, validation, test):
    """Evaluate one saved model."""

    model_path = (
        MODELS_DIR / "xgboost_rul.json"
        if model_name == "xgboost"
        else MODELS_DIR / f"{model_name}_rul.pt"
    )

    if not model_path.exists():
        raise FileNotFoundError(f"Missing model: {model_path}")

    if model_name == "xgboost":
        model = XGBoostRULModel.load(str(model_path))

        X_val = validation["X"][:, -1, :]
        X_test = test["X"][:, -1, :]

    else:
        model = SequenceRULTrainer.load(str(model_path))

        X_val = validation["X"]
        X_test = test["X"]

    # Predict validation and test data
    val_predictions = seeded_predict(model, X_val)
    test_predictions = seeded_predict(model, X_test)

    # Select the final available cycle for every test engine
    last_indices = (
        test["meta"]
        .groupby("unit_id", sort=False)
        .tail(1)
        .index.to_numpy()
    )

    last_predictions = seeded_predict(model, X_test[last_indices])

    results = {
        "validation": calculate_metrics(
            validation["y"], val_predictions
        ),
        "test_all_cycles": calculate_metrics(
            test["y"], test_predictions
        ),
        "test_last_cycle": calculate_metrics(
            test["y"][last_indices], last_predictions
        ),
        # Serving latency: one sample, full uncertainty output (MC Dropout for DL).
        "latency": measure_latency(
            lambda row: seeded_predict(model, row), X_test[:1]
        ),
    }

    short_metrics = _evaluate_short_test_engines(model_name, model, test["processed"])
    if short_metrics is not None:
        results["test_short_engines_lt59"] = short_metrics

    return results


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading validation data...")
    validation = load_split("validation")

    print("Loading test data...")
    test = load_split("test")

    print(f"Window size: {WINDOW}")
    print(f"Validation sequences: {len(validation['X'])}")
    print(f"Test sequences: {len(test['X'])}")

    model_names = ["xgboost", "lstm", "gru", "cnn1d"]

    report = {
        "_meta": {
            "mc_dropout_seed": MC_SEED,
            "window": WINDOW,
        }
    }

    for name in model_names:
        print(f"\nEvaluating {name.upper()}...")

        results = evaluate_model(name, validation, test)
        report[name] = results

        for split_name, metrics in results.items():
            print(f"  {split_name}: {metrics}")

    # Keep the autoencoder section written by anomaly_detection/evaluate_autoencoder.py
    # (the test set is measured once there and must not be overwritten here).
    previous = load_report()

    if AE_KEY in previous:
        report[AE_KEY] = previous[AE_KEY]

    # Save detailed metrics
    results_df = write_csv(report)

    csv_path = OUTPUT_DIR / "evaluation_metrics.csv"

    save_report(report)
    json_path = OUTPUT_DIR / "evaluation_report.json"

    print("\nEvaluation completed successfully!")
    print(f"CSV report: {csv_path}")
    print(f"JSON report: {json_path}")


if __name__ == "__main__":
    main()