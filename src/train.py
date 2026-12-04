"""Train and evaluate XGBoost, LSTM, GRU, and 1D-CNN RUL regressors on FD001."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from alert_logic import ANOMALY_RUL, failure_probability  # noqa: E402
from features import (  # noqa: E402
    WINDOW,
    create_features,
    create_windows,
    model_feature_columns,
)
from models.rul import DLTrainConfig, SequenceRULTrainer, XGBoostRULModel  # noqa: E402
from preprocessing import RUL_CAP  # noqa: E402

PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODELS = ("xgboost", "lstm", "gru", "cnn1d")
DEFAULT_SEEDS = (42, 43, 44)


def _failure_calibration_metrics(
    y_true: np.ndarray,
    rul_mean: np.ndarray,
    rul_std: np.ndarray,
    horizon: float = ANOMALY_RUL,
    n_bins: int = 5,
) -> dict:
    """Compute Brier score and binned reliability curve for P(RUL <= 30)."""
    y_bin = (y_true <= horizon).astype(np.float64)
    probs = np.array(
        [failure_probability(float(m), float(s), horizon=horizon) for m, s in zip(rul_mean, rul_std)],
        dtype=np.float64,
    )
    brier = float(np.mean((probs - y_bin) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            bins.append(
                {
                    "bin": f"{lo:.1f}-{hi:.1f}",
                    "count": int(np.sum(mask)),
                    "mean_pred_prob": round(float(np.mean(probs[mask])), 4),
                    "observed_freq": round(float(np.mean(y_bin[mask])), 4),
                }
            )
    return {
        "brier_score": round(brier, 4),
        "reliability_bins": bins,
    }


def _metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    rul_std: np.ndarray | None = None,
) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    cov = float(np.mean((y_true >= lower) & (y_true <= upper)))
    width = float(np.mean(upper - lower))
    out: dict = {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "pi90_coverage": round(cov, 4),
        "pi90_mean_width": round(width, 2),
    }
    if rul_std is not None:
        cal = _failure_calibration_metrics(y_true, y_pred, rul_std)
        out["brier_score"] = cal["brier_score"]
        out["reliability_bins"] = cal["reliability_bins"]
    return out


def _last_cycle_indices(meta: pd.DataFrame) -> np.ndarray:
    return meta.groupby("unit_id", sort=False).tail(1).index.to_numpy()


def _split_val_engines(meta: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint engine-level split of validation set: early stopping vs selection/calibration."""
    units = np.sort(meta["unit_id"].unique())
    mid = max(1, len(units) // 2)
    es_units = set(units[:mid])
    es_mask = meta["unit_id"].isin(es_units).to_numpy()
    sel_mask = ~es_mask
    if not np.any(sel_mask):
        sel_mask = es_mask
    return es_mask, sel_mask


def _build_splits() -> dict:
    splits = {}
    for name in ("train", "validation", "test"):
        path = PROCESSED_DIR / f"{name}_processed.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}; run `python src/preprocessing.py` first")
        processed = pd.read_csv(path)
        featured = create_features(processed, window=WINDOW)
        meta, X, y = create_windows(featured, window=WINDOW, target_column="RUL", group_column="unit_id")
        splits[name] = {
            "processed": processed,
            "featured": featured,
            "meta": meta,
            "X": X,
            "y": y.to_numpy(dtype=np.float32),
        }
    return splits


def _train_xgboost(splits: dict, seeds: list[int]) -> dict:
    X_train = splits["train"]["X"][:, -1, :]
    y_train = splits["train"]["y"]
    groups = splits["train"]["meta"]["unit_id"].to_numpy()

    X_val = splits["validation"]["X"][:, -1, :]
    y_val = splits["validation"]["y"]
    es_mask, sel_mask = _split_val_engines(splits["validation"]["meta"])

    X_test = splits["test"]["X"][:, -1, :]
    y_test = splits["test"]["y"]
    last_idx = _last_cycle_indices(splits["test"]["meta"])

    base_seed = seeds[0]
    gkf = GroupKFold(n_splits=5)
    cv_rmses = []
    for fold_id, (tr_idx, va_idx) in enumerate(gkf.split(X_train, y_train, groups)):
        fold_model = XGBoostRULModel(random_state=base_seed + fold_id)
        fold_model.fit(X_train[tr_idx], y_train[tr_idx])
        fold_pred = fold_model.predict(X_train[va_idx])
        cv_rmses.append(float(np.sqrt(mean_squared_error(y_train[va_idx], fold_pred))))

    # Hyperparameter tuning on disjoint validation selection split
    xgb_candidates = [
        {"n_estimators": 300, "max_depth": 4, "learning_rate": 0.05},
        {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05},
        {"n_estimators": 400, "max_depth": 5, "learning_rate": 0.03},
    ]
    best_hp = xgb_candidates[1]
    best_sel_rmse = float("inf")
    for hp in xgb_candidates:
        cand = XGBoostRULModel(random_state=base_seed, **hp)
        cand.fit(X_train, y_train, X_val[es_mask], y_val[es_mask])
        sel_rmse = float(np.sqrt(mean_squared_error(y_val[sel_mask], cand.predict(X_val[sel_mask]))))
        if sel_rmse < best_sel_rmse:
            best_sel_rmse = sel_rmse
            best_hp = hp

    # Multi-seed evaluation + conformal calibration
    seed_val_rmses = []
    best_model = None
    best_seed_rmse = float("inf")
    for s in seeds:
        m = XGBoostRULModel(random_state=s, **best_hp)
        m.fit(X_train, y_train, X_val[es_mask], y_val[es_mask])
        m.calibrate_conformal(X_val[sel_mask], y_val[sel_mask], alpha=0.10)
        s_rmse = float(np.sqrt(mean_squared_error(y_val[sel_mask], m.predict(X_val[sel_mask]))))
        seed_val_rmses.append(s_rmse)
        if s_rmse < best_seed_rmse:
            best_seed_rmse = s_rmse
            best_model = m

    assert best_model is not None
    val_unc = best_model.predict_with_uncertainty(X_val)
    test_unc = best_model.predict_with_uncertainty(X_test)
    test_last_unc = best_model.predict_with_uncertainty(X_test[last_idx])

    artifact_path = MODELS_DIR / "xgboost_rul.json"
    best_model.save(str(artifact_path))

    return {
        "model": "xgboost",
        "hyperparameters": {**best_model.params, "conformal_q": round(best_model.conformal_q, 4)},
        "cv_rmse_mean": round(float(np.mean(cv_rmses)), 4),
        "cv_rmse_std": round(float(np.std(cv_rmses)), 4),
        "multi_seed_val_rmse_mean": round(float(np.mean(seed_val_rmses)), 4),
        "multi_seed_val_rmse_std": round(float(np.std(seed_val_rmses)), 4),
        "validation": _metrics(
            y_val, val_unc["rul_mean"], val_unc["rul_lower"], val_unc["rul_upper"], val_unc["rul_std"]
        ),
        "test_all_cycles": _metrics(
            y_test, test_unc["rul_mean"], test_unc["rul_lower"], test_unc["rul_upper"], test_unc["rul_std"]
        ),
        "test_last_cycle": _metrics(
            y_test[last_idx],
            test_last_unc["rul_mean"],
            test_last_unc["rul_lower"],
            test_last_unc["rul_upper"],
            test_last_unc["rul_std"],
        ),
        "artifact": artifact_path.relative_to(PROJECT_ROOT).as_posix(),
    }


def _train_dl_model(arch: str, splits: dict, input_dim: int, epochs: int, seeds: list[int]) -> dict:
    X_train, y_train = splits["train"]["X"], splits["train"]["y"]
    X_val, y_val = splits["validation"]["X"], splits["validation"]["y"]
    es_mask, sel_mask = _split_val_engines(splits["validation"]["meta"])

    X_test, y_test = splits["test"]["X"], splits["test"]["y"]
    last_idx = _last_cycle_indices(splits["test"]["meta"])

    base_seed = seeds[0]
    # Hyperparameter tuning for GRU (and default grid for LSTM/1D-CNN)
    if arch == "gru":
        candidates = [
            {"hidden_dim": 64, "lr": 1e-3, "dropout": 0.25},
            {"hidden_dim": 96, "lr": 1e-3, "dropout": 0.25},
            {"hidden_dim": 64, "lr": 5e-4, "dropout": 0.20},
        ]
    else:
        candidates = [
            {"hidden_dim": 64, "lr": 1e-3, "dropout": 0.25},
        ]

    best_hp = candidates[0]
    best_sel_rmse = float("inf")
    for hp in candidates:
        cand_cfg = DLTrainConfig(
            arch=arch,
            input_dim=input_dim,
            hidden_dim=hp["hidden_dim"],
            num_layers=2,
            dropout=hp["dropout"],
            lr=hp["lr"],
            weight_decay=1e-4,
            batch_size=64,
            epochs=epochs,
            patience=6,
            mc_samples=30,
            seed=base_seed,
        )
        cand_trainer = SequenceRULTrainer(cand_cfg)
        cand_trainer.fit(X_train, y_train, X_val[es_mask], y_val[es_mask])
        sel_preds = cand_trainer.predict(X_val[sel_mask])
        sel_rmse = float(np.sqrt(mean_squared_error(y_val[sel_mask], sel_preds)))
        if sel_rmse < best_sel_rmse:
            best_sel_rmse = sel_rmse
            best_hp = hp

    # Multi-seed training + split-conformal calibration on held-out validation engines
    seed_val_rmses = []
    best_trainer = None
    best_seed_rmse = float("inf")
    for s in seeds:
        cfg = DLTrainConfig(
            arch=arch,
            input_dim=input_dim,
            hidden_dim=best_hp["hidden_dim"],
            num_layers=2,
            dropout=best_hp["dropout"],
            lr=best_hp["lr"],
            weight_decay=1e-4,
            batch_size=64,
            epochs=epochs,
            patience=6,
            mc_samples=30,
            seed=s,
        )
        trainer = SequenceRULTrainer(cfg)
        trainer.fit(X_train, y_train, X_val[es_mask], y_val[es_mask])
        trainer.calibrate_conformal(X_val[sel_mask], y_val[sel_mask], alpha=0.10)
        s_rmse = float(np.sqrt(mean_squared_error(y_val[sel_mask], trainer.predict(X_val[sel_mask]))))
        seed_val_rmses.append(s_rmse)
        if s_rmse < best_seed_rmse:
            best_seed_rmse = s_rmse
            best_trainer = trainer

    assert best_trainer is not None
    val_unc = best_trainer.predict_with_uncertainty(X_val)
    test_unc = best_trainer.predict_with_uncertainty(X_test)
    test_last_unc = best_trainer.predict_with_uncertainty(X_test[last_idx])

    artifact_path = MODELS_DIR / f"{arch}_rul.pt"
    best_trainer.save(str(artifact_path))

    return {
        "model": arch,
        "hyperparameters": best_trainer.config.__dict__,
        "multi_seed_val_rmse_mean": round(float(np.mean(seed_val_rmses)), 4),
        "multi_seed_val_rmse_std": round(float(np.std(seed_val_rmses)), 4),
        "validation": _metrics(
            y_val, val_unc["rul_mean"], val_unc["rul_lower"], val_unc["rul_upper"], val_unc["rul_std"]
        ),
        "test_all_cycles": _metrics(
            y_test, test_unc["rul_mean"], test_unc["rul_lower"], test_unc["rul_upper"], test_unc["rul_std"]
        ),
        "test_last_cycle": _metrics(
            y_test[last_idx],
            test_last_unc["rul_mean"],
            test_last_unc["rul_lower"],
            test_last_unc["rul_upper"],
            test_last_unc["rul_std"],
        ),
        "artifact": artifact_path.relative_to(PROJECT_ROOT).as_posix(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HexaMind RUL benchmark models.")
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS), choices=DEFAULT_MODELS)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    args = parser.parse_args()

    seeds = args.seeds if args.seeds else [args.seed + i for i in range(len(DEFAULT_SEEDS))]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    splits = _build_splits()
    feature_cols = model_feature_columns(splits["train"]["processed"].columns.tolist())
    input_dim = len(feature_cols)

    runs = []
    for name in args.models:
        print(f"=== Training {name.upper()} (seeds={seeds}) ===")
        if name == "xgboost":
            runs.append(_train_xgboost(splits, seeds=seeds))
        else:
            runs.append(_train_dl_model(name, splits, input_dim=input_dim, epochs=args.epochs, seeds=seeds))

    best_run = min(runs, key=lambda r: r["validation"]["rmse"])
    summary = {
        "best_model_by_val_rmse": best_run["model"],
        "window_size": WINDOW,
        "num_features": input_dim,
        "rul_cap": RUL_CAP,
        "seeds": seeds,
        "runs": runs,
    }
    summary_path = MODELS_DIR / "training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved summary to {summary_path}")
    print(f"Best model by validation RMSE: {best_run['model']} ({best_run['validation']['rmse']})")


if __name__ == "__main__":
    main()
