"""Single place for project paths. No machine-specific absolute paths anywhere else.

Override the defaults with environment variables when the data or models live elsewhere:
    RUL_DATA_DIR    folder holding train/validation/test _processed.csv
    RUL_MODELS_DIR  folder holding the saved RUL models
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = Path(os.environ.get("RUL_DATA_DIR", PROJECT_ROOT / "data" / "processed"))
MODELS_DIR = Path(os.environ.get("RUL_MODELS_DIR", PROJECT_ROOT / "models"))
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RESULTS_DIR = PROJECT_ROOT / "results"
AE_DIR = RESULTS_DIR / "autoencoder"
DRIFT_DIR = RESULTS_DIR / "drift_monitor"
EVALUATION_DIR = PROJECT_ROOT / "evaluation" / "results"
SHAP_DIR = PROJECT_ROOT / "explainability" / "results" / "shap"

# Autoencoder targets (used for the "Met?" column in evaluation_report.json).
AE_TARGET_PR_AUC = 0.85
AE_ANOMALY_RUL = 30          # anomaly label: RUL <= 30
AE_HEALTHY_RUL = 125         # healthy proxy used for training: RUL == 125
AE_PRECISION_FLOOR = 0.80


def processed_path(name):
    """Path of <name>_processed.csv (name: train / validation / test)."""
    path = DATA_DIR / f"{name}_processed.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing processed data: {path}. "
            "Put the files in data/processed or set RUL_DATA_DIR."
        )
    return path
