"""Evaluate the temporal Autoencoder on the held-out test dataset.

The test set is measured ONCE, with the single threshold selected on validation
(config.json["threshold"], written by evaluate_ae_validation.py). Results go to
evaluation/results/evaluation_report.json with a "Met?" Yes/No against the target.
Re-running is refused unless --force is given, so the test set is not tuned against.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoencoder import Autoencoder
from ae_features import build_ae_features, clean_rows, normalize_score
from src.ae_metrics import anomaly_metrics, met_target
from src.config import AE_ANOMALY_RUL, AE_DIR, AE_TARGET_PR_AUC, processed_path
from src.latency import measure_latency
from src.report import AE_KEY, load_report, save_report, write_csv


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force", action="store_true",
        help="Re-measure the test set even though it was already measured.",
    )
    args = parser.parse_args()

    model_dir = AE_DIR
    output_dir = AE_DIR

    report = load_report()

    if AE_KEY in report and "test_all_cycles" in report[AE_KEY] and not args.force:
        raise SystemExit(
            "The test set was already measured (see evaluation_report.json). "
            "Pass --force only if the model changed."
        )

    # Load training artifacts.
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    with open(model_dir / "feature_names.json", "r", encoding="utf-8") as f:
        feature_columns = json.load(f)

    validation_metrics_path = model_dir / "validation_metrics.json"
    validation_scores_path = model_dir / "validation_anomaly_metrics_data.csv"

    if not validation_metrics_path.exists() or not validation_scores_path.exists():
        raise SystemExit(
            "Run evaluate_ae_validation.py first: the threshold must be chosen on validation."
        )

    with open(validation_metrics_path, "r", encoding="utf-8") as f:
        validation_metrics = json.load(f)

    # ONE threshold: the validation-selected one stored in config.json.
    threshold = float(config["threshold"])

    if abs(threshold - validation_metrics["Selected_threshold"]) > 1e-12:
        raise SystemExit(
            "config.json threshold differs from the validation-selected threshold. "
            "Re-run evaluate_ae_validation.py."
        )

    test_data = pd.read_csv(processed_path("test"))

    # Apply the same temporal feature engineering.
    test_data, test_features = build_ae_features(
        test_data,
        window=config["window"],
        feature_set=config["feature_set"],
    )

    if test_features != feature_columns:
        raise ValueError("Test feature set does not match training features.")

    evaluated = clean_rows(test_data, feature_columns)
    evaluated = evaluated.loc[evaluated["RUL"].notna()].copy()

    x_test = evaluated[feature_columns].to_numpy(dtype=np.float32)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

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

    x_tensor = torch.tensor(
        x_test,
        dtype=torch.float32,
    ).to(device)

    scores, predictions = model.detect(
        x_tensor,
        threshold,
    )

    scores = scores.cpu().numpy()
    predictions = predictions.cpu().numpy()

    y_true = (evaluated["RUL"].to_numpy() <= AE_ANOMALY_RUL).astype(int)
    last_mask = (
        evaluated["cycle"] == evaluated.groupby("unit_id")["cycle"].transform("max")
    ).to_numpy()

    results = evaluated.copy()

    results["Anomaly_Score"] = scores
    results["Anomaly_Score_Normalized"] = normalize_score(scores, threshold)
    results["Anomaly"] = predictions
    results["Stage3_Anomaly"] = y_true

    output_dir.mkdir(parents=True, exist_ok=True)

    results.to_csv(
        output_dir / "test_anomaly_results.csv",
        index=False,
    )

    # Validation numbers at the same threshold, from the saved validation scores.
    validation_rows = pd.read_csv(validation_scores_path)
    validation_result = anomaly_metrics(
        validation_rows["Stage3_Anomaly"], validation_rows["Anomaly_Score"], threshold
    )

    test_all = anomaly_metrics(y_true, scores, threshold)
    test_last = anomaly_metrics(y_true[last_mask], scores[last_mask], threshold)

    # Latency of scoring one row (CPU, includes the normalization).
    single = x_tensor[:1].cpu()
    model_cpu = model.cpu()
    latency = measure_latency(
        lambda row: model_cpu.normalized_score(row, threshold), single
    )

    targets = {
        "PR_AUC_validation": met_target(validation_result["PR_AUC"]),
        "PR_AUC_test_all_cycles": met_target(test_all["PR_AUC"]),
        "PR_AUC_test_last_cycle": met_target(test_last["PR_AUC"]),
    }
    targets["overall_Met?"] = (
        "Yes" if all(t["Met?"] == "Yes" for t in targets.values()) else "No"
    )

    report[AE_KEY] = {
        "label_definition": f"RUL <= {AE_ANOMALY_RUL}",
        "feature_set": config["feature_set"],
        "window": config["window"],
        "threshold": threshold,
        "threshold_source": config["threshold_source"],
        "normalized_threshold": 0.5,
        "target_PR_AUC": AE_TARGET_PR_AUC,
        "validation": validation_result,
        "test_all_cycles": test_all,
        "test_last_cycle": test_last,
        "latency": latency,
        "targets": targets,
        "test_measured_once": True,
    }

    save_report(report)
    write_csv(report)

    total = len(predictions)
    anomaly_count = int(predictions.sum())

    print("\n--- Temporal Autoencoder Test Evaluation ---")
    print(f"Test samples evaluated: {total}")
    print(f"Threshold (selected on validation): {threshold:.6f}")
    print(f"Detected anomalies: {anomaly_count} ({anomaly_count / total * 100:.2f}%)")

    for split, metrics in (
        ("validation", validation_result),
        ("test_all_cycles", test_all),
        ("test_last_cycle", test_last),
    ):
        print(
            f"{split}: PR-AUC={metrics['PR_AUC']:.4f} "
            f"ROC-AUC={metrics['ROC_AUC']:.4f} "
            f"Precision={metrics['Precision']:.4f} Recall={metrics['Recall']:.4f}"
        )

    for name, entry in targets.items():
        if isinstance(entry, dict):
            print(f"{name}: target {entry['target']} actual {entry['actual']} Met? {entry['Met?']}")

    print(f"Overall Met?: {targets['overall_Met?']}")
    print("\nResults saved to:")
    print((output_dir / "test_anomaly_results.csv").resolve())


if __name__ == "__main__":
    main()
