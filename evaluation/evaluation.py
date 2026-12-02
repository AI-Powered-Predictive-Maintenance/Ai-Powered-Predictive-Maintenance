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

from src.config import EVALUATION_DIR, MODELS_DIR, processed_path
from src.features import WINDOW, create_features, create_windows
from src.latency import measure_latency
from src.report import AE_KEY, load_report, save_report, write_csv
from src.rul import XGBoostRULModel, SequenceRULTrainer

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


def calculate_metrics(y_true, predictions):
    """Calculate regression and 90% prediction interval metrics."""

    y_pred = predictions["rul_mean"]
    lower = predictions["rul_lower"]
    upper = predictions["rul_upper"]

    return {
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
        "meta": meta,
        "X": X,
        "y": y.to_numpy(dtype=np.float32),
    }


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

    if model_name == "xgboost":
        last_predictions = seeded_predict(model, X_test[last_indices])
    else:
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
