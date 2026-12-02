"""Train a healthy-only temporal Autoencoder and calibrate on healthy validation."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from autoencoder import Autoencoder
from ae_features import FEATURE_SETS, WINDOW, build_ae_features, clean_rows
from src.config import AE_DIR, AE_HEALTHY_RUL, processed_path


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--train", default=None)
    parser.add_argument("--validation", default=None)
    parser.add_argument("--output", default=str(AE_DIR))

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--latent_dim", type=int, default=16)
    parser.add_argument("--percentile", type=float, default=95)
    parser.add_argument("--healthy_rul", type=float, default=AE_HEALTHY_RUL)
    parser.add_argument("--window", type=int, default=WINDOW)
    parser.add_argument(
        "--feature_set", choices=FEATURE_SETS, default="engineered",
        help="engineered = sensor rolling mean/std/EWMA only; all = full 62 columns. "
             "Pick by validation PR-AUC (evaluate_ae_validation.py).",
    )

    args = parser.parse_args()

    torch.manual_seed(42)
    np.random.seed(42)

    # Load datasets (defaults: data/processed or RUL_DATA_DIR).
    train_data = pd.read_csv(args.train or processed_path("train"))
    validation_data = pd.read_csv(args.validation or processed_path("validation"))

    # Generate temporal features independently for each dataset.
    train_data, feature_columns = build_ae_features(
        train_data, window=args.window, feature_set=args.feature_set
    )
    validation_data, validation_features = build_ae_features(
        validation_data, window=args.window, feature_set=args.feature_set
    )

    if feature_columns != validation_features:
        raise ValueError("Train and validation feature sets do not match.")

    # Use RUL=125 as a proxy for healthy operational data.
    train_healthy = train_data[
        train_data["RUL"] == args.healthy_rul
    ].copy()

    validation_healthy = validation_data[
        validation_data["RUL"] == args.healthy_rul
    ].copy()

    if train_healthy.empty or validation_healthy.empty:
        raise ValueError("Healthy subset is empty.")

    # Remove rows containing missing or infinite feature values.
    train_healthy = clean_rows(train_healthy, feature_columns)
    validation_healthy = clean_rows(validation_healthy, feature_columns)

    # The processed data is already scaled by the project scaler, and the features come
    # from src/features.py, so the backend can build the same input without a private scaler.
    x_train = train_healthy[feature_columns].to_numpy(dtype=np.float32)
    x_validation = validation_healthy[feature_columns].to_numpy(dtype=np.float32)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    train_tensor = torch.tensor(x_train, dtype=torch.float32)
    validation_tensor = torch.tensor(
        x_validation, dtype=torch.float32
    )

    loader = DataLoader(
        TensorDataset(train_tensor),
        batch_size=args.batch_size,
        shuffle=True,
    )

    model = Autoencoder(
        input_dim=len(feature_columns),
        latent_dim=args.latent_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-3
    )

    criterion = nn.MSELoss()

    # Train exclusively on healthy training data.
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for (batch,) in loader:
            batch = batch.to(device)

            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = criterion(reconstructed, batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(batch)

        avg_loss = total_loss / len(train_tensor)

        print(
            f"Epoch {epoch + 1}/{args.epochs} "
            f"- Healthy Train Loss: {avg_loss:.6f}"
        )

    # Provisional threshold from healthy validation data only. The final operating
    # threshold is selected on labelled validation data by evaluate_ae_validation.py
    # and written back to config.json["threshold"] (one threshold for everything).
    model.eval()

    validation_scores = model.anomaly_score(
        validation_tensor.to(device)
    ).cpu().numpy()

    threshold = float(
        np.percentile(validation_scores, args.percentile)
    )

    # Save artifacts.
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        model.state_dict(),
        output_dir / "autoencoder.pt"
    )

    with open(
        output_dir / "feature_names.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(feature_columns, f, indent=2)

    config = {
        "input_dim": len(feature_columns),
        "latent_dim": args.latent_dim,
        "threshold": threshold,
        "threshold_source": f"healthy_validation_p{args.percentile:g} (provisional)",
        "percentile": args.percentile,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "healthy_rul_proxy": args.healthy_rul,
        "train_healthy_rows": len(train_healthy),
        "validation_healthy_rows": len(validation_healthy),
        "window": args.window,
        "feature_set": args.feature_set,
        "feature_source": "src/features.py",
        "scaling": "processed CSVs are pre-scaled by artifacts/scaler.joblib; no private scaler",
        "score_normalization": "score / (score + threshold)",
    }

    with open(
        output_dir / "config.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(config, f, indent=2)

    np.save(
        output_dir / "validation_scores.npy",
        validation_scores
    )

    print("\nHealthy-only training completed!")
    print(f"Healthy train rows: {len(train_healthy)}")
    print(f"Healthy validation rows: {len(validation_healthy)}")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Provisional threshold: {threshold:.6f}")
    print(f"Artifacts saved in: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
