"""Read / write evaluation_report.json and rebuild evaluation_metrics.csv from it.

The JSON is the single source of truth. RUL models are written by evaluation.py,
the autoencoder section by anomaly_detection/evaluate_autoencoder.py; each script
keeps the other's section untouched.
"""
import json

import pandas as pd

from src.config import EVALUATION_DIR

REPORT_PATH = EVALUATION_DIR / "evaluation_report.json"
CSV_PATH = EVALUATION_DIR / "evaluation_metrics.csv"

SPLITS = ("validation", "test_all_cycles", "test_last_cycle")
AE_KEY = "autoencoder"


def load_report():
    if REPORT_PATH.exists():
        return json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    return {}


def save_report(report):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")


def report_to_rows(report):
    """Flatten the report: one row per (model, split) plus a latency row per model."""
    rows = []

    for name, section in report.items():
        if name.startswith("_"):
            continue

        for split in SPLITS:
            if split in section:
                rows.append({
                    "Model": name.upper(),
                    "Evaluation": split,
                    **section[split],
                })

        if "latency" in section:
            rows.append({
                "Model": name.upper(),
                "Evaluation": "latency",
                "Latency_ms_median": section["latency"]["latency_ms_median"],
                "Latency_ms_p95": section["latency"]["latency_ms_p95"],
            })

    return rows


def write_csv(report):
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(report_to_rows(report))
    frame.to_csv(CSV_PATH, index=False)
    return frame
