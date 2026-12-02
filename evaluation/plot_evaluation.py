
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Project paths
ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "evaluation" / "results"

CSV_PATH = RESULTS_DIR / "evaluation_metrics.csv"

# Load evaluation results
df = pd.read_csv(CSV_PATH)

# Use only the final cycle of each test engine
last_cycle = df[df["Evaluation"] == "test_last_cycle"].copy()

# The autoencoder row has anomaly metrics, not RMSE / MAE.
last_cycle = last_cycle.dropna(subset=["RMSE"])

if last_cycle.empty:
    raise ValueError("No test_last_cycle results found.")

# Sort models by RMSE
last_cycle = last_cycle.sort_values("RMSE")

# RMSE comparison
plt.figure(figsize=(9, 5))
plt.bar(last_cycle["Model"], last_cycle["RMSE"])
plt.title("RUL Model Comparison - RMSE (Last Cycle)")
plt.xlabel("Model")
plt.ylabel("RMSE")
plt.tight_layout()

rmse_path = RESULTS_DIR / "evaluation_rmse_comparison.png"
plt.savefig(rmse_path, dpi=300)
plt.close()

# MAE comparison
last_cycle = last_cycle.sort_values("MAE")

plt.figure(figsize=(9, 5))
plt.bar(last_cycle["Model"], last_cycle["MAE"])
plt.title("RUL Model Comparison - MAE (Last Cycle)")
plt.xlabel("Model")
plt.ylabel("MAE")
plt.tight_layout()

mae_path = RESULTS_DIR / "evaluation_mae_comparison.png"
plt.savefig(mae_path, dpi=300)
plt.close()

print("Evaluation plots created successfully!")
print(f"RMSE plot: {rmse_path}")
print(f"MAE plot: {mae_path}")
