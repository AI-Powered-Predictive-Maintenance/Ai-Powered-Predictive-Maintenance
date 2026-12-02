
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
import xgboost as xgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

from src.config import DATA_DIR, MODELS_DIR, SHAP_DIR, processed_path
from src.features import (
    WINDOW,
    create_features,
    create_windows,
    model_feature_columns,
)


# =========================================================
# 1. Paths and configuration
# =========================================================

MODEL_PATH = MODELS_DIR / "xgboost_rul_point.json"

OUTPUT_DIR = SHAP_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SIZE = 100
EXPLAIN_SIZE = 1000


# =========================================================
# 2. Load processed datasets
# =========================================================

print("Loading processed datasets...")

train_df = pd.read_csv(processed_path("train"))
test_df = pd.read_csv(processed_path("test"))

print("Train rows:", len(train_df))
print("Test rows:", len(test_df))


# =========================================================
# 3. Recreate the original training features
# =========================================================

print("\nCreating engineered features...")

train_featured = create_features(
    train_df,
    window=WINDOW
)

test_featured = create_features(
    test_df,
    window=WINDOW
)

feature_names = model_feature_columns(
    train_df.columns.tolist()
)

print("Window size:", WINDOW)
print("Feature names count:", len(feature_names))


# =========================================================
# 4. Recreate sequences used during model training
# =========================================================

print("\nCreating sequences...")

_, X_train_seq, _ = create_windows(
    train_featured,
    window=WINDOW,
    target_column="RUL",
    group_column="unit_id"
)

_, X_test_seq, y_test = create_windows(
    test_featured,
    window=WINDOW,
    target_column="RUL",
    group_column="unit_id"
)

# XGBoost uses the last timestep of each sequence
X_train = X_train_seq[:, -1, :]
X_test = X_test_seq[:, -1, :]

print("Training data shape:", X_train.shape)
print("Test data shape:", X_test.shape)
print("Feature names:", len(feature_names))


# =========================================================
# 5. Validate feature dimensions
# =========================================================

if X_train.shape[1] != len(feature_names):
    raise ValueError(
        "Training feature count does not match feature names."
    )

if X_test.shape[1] != len(feature_names):
    raise ValueError(
        "Test feature count does not match feature names."
    )

if X_train.shape[1] != 62:
    raise ValueError(
        f"Expected 62 features, got {X_train.shape[1]}"
    )


# =========================================================
# 6. Load trained XGBoost model
# =========================================================

print("\nLoading XGBoost model...")

model = xgb.XGBRegressor()
model.load_model(str(MODEL_PATH))

booster = model.get_booster()

expected_features = booster.num_features()

print("Model expected features:", expected_features)

if expected_features != len(feature_names):
    raise ValueError(
        "Model feature count does not match dataset features."
    )


# =========================================================
# 7. Select reproducible samples
# =========================================================

print("\nSelecting samples for SHAP...")

rng = np.random.default_rng(RANDOM_STATE)

background_size = min(
    BACKGROUND_SIZE,
    len(X_train)
)

explain_size = min(
    EXPLAIN_SIZE,
    len(X_test)
)

background_indices = rng.choice(
    len(X_train),
    size=background_size,
    replace=False
)

explain_indices = rng.choice(
    len(X_test),
    size=explain_size,
    replace=False
)

background = X_train[background_indices]

X_explain = X_test[explain_indices]

print("Background samples:", len(background))
print("Explained samples:", len(X_explain))


# =========================================================
# 8. Calculate SHAP values using native XGBoost TreeSHAP
# =========================================================

print("\nCalculating SHAP values...")

# XGBoost native prediction contributions
# The last column represents the bias / expected value.

dmatrix = xgb.DMatrix(X_explain)

contributions = booster.predict(
    dmatrix,
    pred_contribs=True
)

# Separate feature contributions from the bias column
shap_values = contributions[:, :-1]

base_values = contributions[:, -1]

print("SHAP values shape:", shap_values.shape)
print("Base values shape:", base_values.shape)

if shap_values.shape[1] != len(feature_names):
    raise ValueError(
        "SHAP output feature count does not match feature names."
    )


# =========================================================
# 9. Calculate global feature importance
# =========================================================

print("\nCalculating feature importance...")

importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_Absolute_SHAP": importance
})

importance_df = importance_df.sort_values(
    by="Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

importance_df.to_csv(
    OUTPUT_DIR / "shap_feature_importance.csv",
    index=False
)


# =========================================================
# 10. SHAP Summary Plot
# =========================================================

print("\nCreating SHAP summary plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_explain,
    feature_names=feature_names,
    max_display=20,
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 11. SHAP Feature Importance Bar Plot
# =========================================================

print("\nCreating SHAP bar plot...")

plt.figure()

shap.summary_plot(
    shap_values,
    X_explain,
    feature_names=feature_names,
    plot_type="bar",
    max_display=20,
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "shap_bar.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# =========================================================
# 12. Save detailed SHAP values
# =========================================================

print("\nSaving detailed SHAP values...")

shap_df = pd.DataFrame(
    shap_values,
    columns=feature_names
)

shap_df.insert(
    0,
    "Sample_Index",
    explain_indices
)

shap_df["Base_Value"] = base_values

shap_df.to_csv(
    OUTPUT_DIR / "shap_values.csv",
    index=False
)


# =========================================================
# 13. Display final results
# =========================================================

print("\n" + "=" * 55)
print("SHAP ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 55)

print("\nResults saved in:")
print(OUTPUT_DIR)

print("\nTop 10 important features:")

print(
    importance_df.head(10).to_string(index=False)
)

print("\nGenerated files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file.name)
