import pandas as pd
import matplotlib.pyplot as plt

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AE_DIR

data = pd.read_csv(
    AE_DIR / "engine_anomaly_summary.csv"
)

top_10 = data.sort_values(
    "Anomaly_Rate",
    ascending=False
).head(10)

top_10 = top_10.sort_values(
    "Anomaly_Rate",
    ascending=True
)

plt.figure(figsize=(10, 6))

plt.barh(
    top_10["unit_id"].astype(str),
    top_10["Anomaly_Rate"],
    edgecolor="black"
)

plt.title("Top 10 Engines by Anomaly Rate")
plt.xlabel("Anomaly Rate (%)")
plt.ylabel("Engine ID")

plt.tight_layout()

plt.savefig(
    AE_DIR / "top_10_engine_anomalies.png",
    dpi=300
)

plt.show()