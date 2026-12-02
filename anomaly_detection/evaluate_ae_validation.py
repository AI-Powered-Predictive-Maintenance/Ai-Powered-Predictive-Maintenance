"""Evaluate Autoencoder anomaly detection on validation data using RUL <= 30.

This is the ONLY place the operating threshold is chosen (max recall at precision >= 0.80
on validation). It is written to config.json["threshold"], and evaluate_autoencoder.py
then uses that same threshold, unchanged, on the test set.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoencoder import Autoencoder
from ae_features import build_ae_features, clean_rows
from src.ae_metrics import anomaly_metrics, select_threshold
from src.config import AE_ANOMALY_RUL, AE_DIR, processed_path


def main():
    model_dir = AE_DIR

    data = pd.read_csv(processed_path("validation"))

    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(model_dir / "feature_names.json", "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    # Generate features using the same pipeline used during training.
    data, features = build_ae_features(
        data,
        window=config["window"],
        feature_set=config["feature_set"],
    )

    if features != feature_columns:
        raise ValueError("Validation features do not match training features.")

    evaluated = clean_rows(data, feature_columns)
    evaluated = evaluated.loc[evaluated["RUL"].notna()].copy()

    X = evaluated[feature_columns].to_numpy(dtype=np.float32)

    # Stage 3 anomaly definition.
    y_true = (evaluated["RUL"].to_numpy() <= AE_ANOMALY_RUL).astype(int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = Autoencoder(
        input_dim=config["input_dim"],
        latent_dim=config["latent_dim"],
    ).to(device)

    model.load_state_dict(
        torch.load(
            model_dir / "autoencoder.pt",
            map_location=device,
        )
    )

    model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
        scores = model.anomaly_score(X_tensor).cpu().numpy()

    if len(np.unique(y_true)) < 2:
        raise ValueError("Validation labels must contain both classes.")

    # Select the single operating threshold on validation.
    best_threshold, best_precision, best_recall = select_threshold(y_true, scores)

    if best_threshold is None:
        # Keep the provisional healthy-percentile threshold; report it honestly.
        operating_threshold = float(config["threshold"])
        threshold_source = "healthy_validation_percentile (no threshold reached precision 0.80)"
    else:
        operating_threshold = best_threshold
        threshold_source = "validation_precision_0.80"

    summary = anomaly_metrics(y_true, scores, operating_threshold)
    pr_auc = summary["PR_AUC"]
    roc_auc = summary["ROC_AUC"]

    results = evaluated.copy()
    results["Stage3_Anomaly"] = y_true
    results["Anomaly_Score"] = scores

    results.to_csv(
        model_dir / "validation_anomaly_metrics_data.csv",
        index=False,
    )

    metrics = {
        "label_definition": f"RUL <= {AE_ANOMALY_RUL}",
        "feature_set": config["feature_set"],
        "window": config["window"],
        "positive_rate": float(y_true.mean()),
        "PR_AUC": float(pr_auc),
        "ROC_AUC": float(roc_auc),
        "Recall_at_precision_0.80": float(best_recall),
        "Precision_at_selected_threshold": (
            float(best_precision) if best_precision is not None else None
        ),
        "Selected_threshold": operating_threshold,
        "threshold_source": threshold_source,
        "samples_evaluated": int(len(y_true)),
    }

    with open(
        model_dir / "validation_metrics.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(metrics, f, indent=4)

    # One threshold for the whole project: the validation-selected one.
    config["healthy_percentile_threshold"] = config.get(
        "healthy_percentile_threshold", config["threshold"]
    )
    config["threshold"] = operating_threshold
    config["threshold_source"] = threshold_source

    with open(model_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print("\n--- Autoencoder Validation Metrics ---")
    print(f"Samples: {len(y_true)}")
    print(f"Positive rate (RUL <= {AE_ANOMALY_RUL}): {y_true.mean():.4f}")
    print(f"PR-AUC: {pr_auc:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")

    if best_precision is not None:
        print(f"Recall at Precision >= 0.80: {best_recall:.4f}")
        print(f"Precision at selected threshold: {best_precision:.4f}")
        print(f"Selected threshold: {best_threshold:.6f}")
    else:
        print("No threshold reached Precision >= 0.80")
        print("Recall at Precision >= 0.80: 0.0000")

    print("\nMetrics saved to:")
    print((model_dir / "validation_metrics.json").resolve())


if __name__ == "__main__":
    main()
