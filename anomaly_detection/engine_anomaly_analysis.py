
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AE_DIR

data = pd.read_csv(
    AE_DIR / "test_anomaly_results.csv"
)

# Summarize anomaly behavior for each engine.
engine_summary = data.groupby("unit_id").agg(
    Total_Cycles=("Anomaly", "count"),
    Anomaly_Count=("Anomaly", "sum"),
    Mean_Anomaly_Score=("Anomaly_Score", "mean"),
    Max_Anomaly_Score=("Anomaly_Score", "max"),
)

engine_summary["Anomaly_Rate"] = (
    engine_summary["Anomaly_Count"]
    / engine_summary["Total_Cycles"]
    * 100
)

engine_summary["Has_Anomaly"] = (
    engine_summary["Anomaly_Count"] > 0
)

engine_summary = engine_summary.sort_values(
    "Anomaly_Rate",
    ascending=False
)

engine_summary.to_csv(
    AE_DIR / "engine_anomaly_summary.csv"
)

# Overall engine-level statistics.
total_engines = len(engine_summary)

engines_with_anomalies = int(
    engine_summary["Has_Anomaly"].sum()
)

engines_without_anomalies = (
    total_engines - engines_with_anomalies
)

print("\n--- Engine-level Anomaly Analysis ---")
print(f"Total engines: {total_engines}")
print(f"Engines with anomalies: {engines_with_anomalies}")
print(f"Engines without anomalies: {engines_without_anomalies}")
print(
    f"Percentage of engines with anomalies: "
    f"{engines_with_anomalies / total_engines * 100:.2f}%"
)

print("\nTop 10 engines by anomaly rate:")
print(engine_summary.head(10).to_string())

print("\nSummary saved to:")
print(
    AE_DIR / "engine_anomaly_summary.csv"
)
