
"""Plot the calibrated Autoencoder anomaly score distribution."""

import json
from pathlib import Path

import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AE_DIR


model_dir = AE_DIR

data = pd.read_csv(
    model_dir / "test_anomaly_results.csv"
)

with open(model_dir / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

threshold = config["threshold"]

plt.figure(figsize=(10, 6))

plt.hist(
    data["Anomaly_Score"],
    bins=50,
    edgecolor="black",
)

plt.axvline(
    threshold,
    linestyle="--",
    linewidth=2,
    label=f"Threshold = {threshold:.6f}",
)

plt.title("Temporal Autoencoder Anomaly Score Distribution")
plt.xlabel("Reconstruction Error (Scaled Features)")
plt.ylabel("Number of Samples")
plt.legend()
plt.tight_layout()

output_path = model_dir / "anomaly_score_distribution.png"

plt.savefig(output_path, dpi=300)
plt.show()

print(f"Plot saved to: {output_path.resolve()}")
