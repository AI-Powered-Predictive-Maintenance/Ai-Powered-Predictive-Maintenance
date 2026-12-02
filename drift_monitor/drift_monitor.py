
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent

sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DRIFT_DIR, processed_path
from src.features import WINDOW, create_features, model_feature_columns

OUTPUT_DIR = DRIFT_DIR

ENGINEERED_SUFFIXES = ("_rolling_mean", "_rolling_std", "_ewma")

# Compare distributions within similar cycle stages.
BINS = [0, 50, 100, 150, 200, 250, 300, 400, np.inf]
LABELS = [
    "1-50", "51-100", "101-150", "151-200",
    "201-250", "251-300", "301-400", "400+"
]
MIN_ROWS_PER_STAGE = 30


def calculate_psi(reference, current, bins=10):
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)

    reference = reference[np.isfinite(reference)]
    current = current[np.isfinite(current)]

    if len(reference) == 0 or len(current) == 0:
        return np.nan

    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))

    if len(edges) < 2:
        return 0.0

    edges[0] = -np.inf
    edges[-1] = np.inf

    ref_counts, _ = np.histogram(reference, bins=edges)
    cur_counts, _ = np.histogram(current, bins=edges)

    ref_pct = ref_counts / len(reference)
    cur_pct = cur_counts / len(current)

    epsilon = 1e-6
    ref_pct = np.clip(ref_pct, epsilon, None)
    cur_pct = np.clip(cur_pct, epsilon, None)

    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def stage_comparison(train_featured, test_featured, feature, stage,
                     min_rows=MIN_ROWS_PER_STAGE):
    reference = train_featured.loc[
        train_featured["stage"] == stage, feature
    ].dropna().values

    current = test_featured.loc[
        test_featured["stage"] == stage, feature
    ].dropna().values

    if len(reference) < min_rows or len(current) < min_rows:
        return None

    psi = calculate_psi(reference, current)

    ks_stat, ks_pvalue = ks_2samp(reference, current)

    return {
        "PSI": psi,
        "KS_Statistic": float(ks_stat),
        "KS_P_Value": float(ks_pvalue),
        "Train_Count": len(reference),
        "Test_Count": len(current),
    }


def _raw_columns(frame):
    """Columns of a processed frame without already-engineered features."""
    return [c for c in frame.columns if not c.endswith(ENGINEERED_SUFFIXES)]


def _featured(frame, window):
    """Accept processed data (features are built) or data that already has them."""
    if any(c.endswith("_rolling_mean") for c in frame.columns):
        return frame.copy()
    return create_features(frame, window=window)


def check_drift(recent_df, reference_df, window=WINDOW,
                min_rows_per_stage=MIN_ROWS_PER_STAGE, output_dir=None):
    """Life-stage-aware drift of `recent_df` against `reference_df`.

    Both frames are processed data with unit_id, cycle and the sensor columns (as in
    train_processed.csv). Features are built with src.features, rows are grouped by
    cycle stage, and PSI / KS are computed per feature inside each stage.

    Returns the per-feature report (sorted by PSI, with Drift_Status Low / Moderate /
    High). The per-stage report is in `result.attrs["stage_report"]`. Nothing is written
    to disk unless `output_dir` is given, so a scheduler can call this directly.
    """
    feature_names = model_feature_columns(_raw_columns(reference_df))

    reference_featured = _featured(reference_df, window)
    recent_featured = _featured(recent_df, window)

    for frame in (reference_featured, recent_featured):
        frame["stage"] = pd.cut(
            frame["cycle"],
            bins=BINS,
            labels=LABELS,
            include_lowest=True
        )

    missing = [c for c in feature_names if c not in recent_featured.columns]
    if missing:
        raise ValueError(f"recent_df is missing features: {missing[:5]}")

    results = []
    stage_rows = []

    for feature in feature_names:
        stage_results = []

        for stage in LABELS:
            result = stage_comparison(
                reference_featured, recent_featured, feature, stage,
                min_rows=min_rows_per_stage,
            )

            if result is not None:
                result["Feature"] = feature
                result["Stage"] = stage
                stage_results.append(result)

        if stage_results:
            stage_rows.extend(stage_results)
            stage_df = pd.DataFrame(stage_results)

            # Weighted mean PSI across comparable stages.
            weights = stage_df["Test_Count"].to_numpy(dtype=float)
            weighted_psi = np.average(stage_df["PSI"], weights=weights)

            weighted_ks = np.average(
                stage_df["KS_Statistic"], weights=weights
            )

            min_pvalue = stage_df["KS_P_Value"].min()

            if weighted_psi < 0.10:
                status = "Low drift"
            elif weighted_psi < 0.25:
                status = "Moderate drift"
            else:
                status = "High drift"

            results.append({
                "Feature": feature,
                "PSI": weighted_psi,
                "KS_Statistic": weighted_ks,
                "KS_P_Value_Min": min_pvalue,
                "Compared_Stages": len(stage_df),
                "Train_Count": int(stage_df["Train_Count"].sum()),
                "Test_Count": int(stage_df["Test_Count"].sum()),
                "Drift_Status": status
            })

    results_df = pd.DataFrame(results)

    if results_df.empty:
        raise RuntimeError(
            "No features could be compared. "
            "Check stage distributions and minimum sample counts."
        )

    results_df = results_df.sort_values(
        "PSI", ascending=False
    ).reset_index(drop=True)

    results_df.attrs["stage_report"] = pd.DataFrame(stage_rows)

    if output_dir is not None:
        save_drift_outputs(results_df, Path(output_dir))

    return results_df


def save_drift_outputs(results_df, output_dir):
    """Write the drift report, per-stage report and top-15 plot."""
    output_dir.mkdir(parents=True, exist_ok=True)

    report_path = output_dir / "drift_report.csv"
    results_df.to_csv(report_path, index=False)

    stage_report_path = output_dir / "drift_stage_report.csv"
    results_df.attrs["stage_report"].to_csv(stage_report_path, index=False)

    # Plot top 15 features.
    top_features = results_df.head(15).sort_values("PSI")

    plt.figure(figsize=(12, 7))
    plt.barh(top_features["Feature"], top_features["PSI"])

    plt.axvline(0.10, linestyle="--", label="0.10")
    plt.axvline(0.25, linestyle="--", label="0.25")

    plt.xlabel("Weighted PSI across comparable cycle stages")
    plt.ylabel("Feature")
    plt.title("Top 15 Features - Life-Stage-Aware Drift")
    plt.legend()
    plt.tight_layout()

    plot_path = output_dir / "drift_top_features.png"
    plt.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close()

    return report_path, stage_report_path, plot_path


def run_drift_monitor():
    print("=" * 60)
    print("LIFE-STAGE-AWARE DRIFT MONITOR")
    print("=" * 60)

    train_df = pd.read_csv(processed_path("train"))
    test_df = pd.read_csv(processed_path("test"))

    print("Train rows:", len(train_df))
    print("Test rows:", len(test_df))
    print("Window:", WINDOW)

    print("\nCalculating stage-wise drift...")

    results_df = check_drift(
        recent_df=test_df,
        reference_df=train_df,
        output_dir=OUTPUT_DIR,
    )

    print("\n" + "=" * 60)
    print("DRIFT MONITOR COMPLETED")
    print("=" * 60)

    print("\nStatus counts:")
    print(results_df["Drift_Status"].value_counts().to_string())

    print("\nTop 10 features:")
    print(results_df.head(10).to_string(index=False))

    print("\nFiles saved in:")
    print(OUTPUT_DIR)

    return results_df


if __name__ == "__main__":
    run_drift_monitor()
