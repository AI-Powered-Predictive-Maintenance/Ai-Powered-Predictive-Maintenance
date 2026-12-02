"""Autoencoder anomaly metrics, one implementation shared by validation and test."""
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)

from src.config import AE_PRECISION_FLOOR, AE_TARGET_PR_AUC


def select_threshold(y_true, scores, precision_floor=AE_PRECISION_FLOOR):
    """Choose the score threshold with max recall among those with precision >= floor.

    Returns (threshold, precision, recall) or (None, None, 0.0) if none qualifies.
    This must only be called on VALIDATION data.
    """
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    eligible = np.where(precision[:-1] >= precision_floor)[0]

    if len(eligible) == 0:
        return None, None, 0.0

    best = eligible[np.argmax(recall[eligible])]
    return float(thresholds[best]), float(precision[best]), float(recall[best])


def anomaly_metrics(y_true, scores, threshold):
    """Metrics at a FIXED threshold (never re-tuned on the data being measured)."""
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores, dtype=float)

    if len(np.unique(y_true)) < 2:
        raise ValueError("Labels must contain both classes.")

    predicted = (scores > threshold).astype(int)
    true_pos = int(((predicted == 1) & (y_true == 1)).sum())
    false_pos = int(((predicted == 1) & (y_true == 0)).sum())
    false_neg = int(((predicted == 0) & (y_true == 1)).sum())

    precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
    recall = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0

    return {
        "PR_AUC": round(float(average_precision_score(y_true, scores)), 4),
        "ROC_AUC": round(float(roc_auc_score(y_true, scores)), 4),
        "Precision": round(float(precision), 4),
        "Recall": round(float(recall), 4),
        "Threshold": float(threshold),
        "Positive_Rate": round(float(y_true.mean()), 4),
        "Samples": int(len(y_true)),
    }


def met_target(actual, target=AE_TARGET_PR_AUC):
    """Honest target check: 'Yes' only if the measured value reaches the target."""
    return {
        "target": target,
        "actual": actual,
        "Met?": "Yes" if actual >= target else "No",
    }
