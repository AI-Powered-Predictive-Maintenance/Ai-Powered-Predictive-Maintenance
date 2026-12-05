"""Robustness study for the RUL models.

Part A: GRU and LSTM seed robustness using validation only.
Part B: GRU hyperparameter tuning using validation only.
Part C: 5-fold cross-validated GRU calibration.

Early stopping uses an inner split of training engines.
Test engines are not used for model or hyperparameter selection.
Production model files are not replaced.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent

for path in (PROJECT_ROOT, PROJECT_ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import calibration as cal
from models.rul import DLTrainConfig, SequenceRULTrainer
from train import _build_splits, _last_cycle_indices

RESULTS = PROJECT_ROOT / "evaluation" / "results" / "robustness_study.json"
FOLD_DIR = PROJECT_ROOT / "data" / "splits" / "group_kfold"

SEEDS = (42, 43, 44)

GRID = (
    {"hidden_dim": 32, "dropout": 0.25},
    {"hidden_dim": 64, "dropout": 0.25},
    {"hidden_dim": 128, "dropout": 0.25},
    {"hidden_dim": 64, "dropout": 0.10},
)

MC_SAMPLES = 30
DIVERGED_RMSE = 30.0


def rmse(y, p):
    return float(
        np.sqrt(
            np.mean(
                (np.asarray(y) - np.asarray(p)) ** 2
            )
        )
    )


def mae(y, p):
    return float(
        np.mean(
            np.abs(
                np.asarray(y) - np.asarray(p)
            )
        )
    )


def inner_split(units: np.ndarray, seed: int):
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=0.15,
        random_state=seed
    )

    fit_idx, stop_idx = next(
        gss.split(units, groups=units)
    )

    return fit_idx, stop_idx


def train_one(
    X,
    y,
    units,
    arch,
    seed,
    epochs,
    hidden_dim=64,
    dropout=0.25
):
    fit_idx, stop_idx = inner_split(units, seed)

    cfg = DLTrainConfig(
        arch=arch,
        input_dim=X.shape[-1],
        hidden_dim=hidden_dim,
        dropout=dropout,
        epochs=epochs,
        patience=6,
        mc_samples=MC_SAMPLES,
        seed=seed
    )

    trainer = SequenceRULTrainer(cfg)

    trainer.fit(
        X[fit_idx],
        y[fit_idx],
        X[stop_idx],
        y[stop_idx]
    )

    return trainer


def mc(trainer, X):
    import torch

    torch.manual_seed(0)

    return trainer.predict_with_uncertainty(
        X,
        n_samples=MC_SAMPLES
    )


def evaluate_validation(trainer, Xv, yv):
    v = mc(trainer, Xv)

    return {
        "val_rmse": rmse(yv, v["rul_mean"]),
        "val_mae": mae(yv, v["rul_mean"])
    }


def summarise(rows, keys):
    ok = [
        r for r in rows
        if r["val_rmse"] < DIVERGED_RMSE
    ]

    out = {
        "runs_total": len(rows),
        "runs_converged": len(ok),
        "all_runs": [
            {
                k: round(float(v), 3)
                for k, v in r.items()
            }
            for r in rows
        ]
    }

    for key in keys:
        values = np.array(
            [r[key] for r in ok],
            dtype=float
        )

        if len(values) == 0:
            out[key] = {
                "mean": None,
                "std": None,
                "runs": []
            }
            continue

        out[key] = {
            "mean": round(float(values.mean()), 3),
            "std": round(
                float(values.std(ddof=1)), 3
            ) if len(values) > 1 else 0.0,
            "runs": [
                round(float(v), 3)
                for v in values
            ]
        }

    return out


def save(report):
    RESULTS.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULTS.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--parts",
        nargs="+",
        default=["A", "B", "C"],
        choices=["A", "B", "C"]
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=35
    )

    args = parser.parse_args()

    sp = _build_splits()

    Xtr = sp["train"]["X"]
    ytr = sp["train"]["y"]

    units_tr = (
        sp["train"]["meta"]["unit_id"].to_numpy()
    )

    Xv = sp["validation"]["X"]
    yv = sp["validation"]["y"]

    Xt = sp["test"]["X"]
    yt = sp["test"]["y"]

    last = _last_cycle_indices(
        sp["test"]["meta"]
    )

    report = (
        json.loads(RESULTS.read_text())
        if RESULTS.is_file()
        else {}
    )

    report["setup"] = {
        "early_stopping": (
            "inner 15% of training engines "
            "using GroupShuffleSplit"
        ),
        "selection": "validation engines only",
        "test": (
            "not used for seed or hyperparameter "
            "selection; evaluated only in Part C "
            "after calibration parameters are fitted"
        ),
        "epochs": args.epochs,
        "mc_samples": MC_SAMPLES
    }

    if "A" in args.parts:
        print(
            "=== Part A: Seeds "
            "(validation only) ==="
        )

        part = {}

        for arch in ("gru", "lstm"):
            rows = []

            for seed in SEEDS:
                t0 = time.time()

                trainer = train_one(
                    Xtr,
                    ytr,
                    units_tr,
                    arch,
                    seed,
                    args.epochs
                )

                res = evaluate_validation(
                    trainer,
                    Xv,
                    yv
                )

                rows.append(res)

                print(
                    f"{arch} seed {seed}: "
                    f"{res} "
                    f"({time.time() - t0:.0f} s)"
                )

            part[arch] = summarise(
                rows,
                ["val_rmse", "val_mae"]
            )

        report["A_seeds"] = part
        save(report)

    if "B" in args.parts:
        print(
            "=== Part B: GRU tuning "
            "(validation only) ==="
        )

        rows = []

        for params in GRID:
            t0 = time.time()

            trainer = train_one(
                Xtr,
                ytr,
                units_tr,
                "gru",
                42,
                args.epochs,
                **params
            )

            res = evaluate_validation(
                trainer,
                Xv,
                yv
            )

            rows.append(
                {
                    **params,
                    **{
                        k: round(v, 3)
                        for k, v in res.items()
                    }
                }
            )

            print(
                f"{params}: {res} "
                f"({time.time() - t0:.0f} s)"
            )

        converged_rows = [
            r for r in rows
            if r["val_rmse"] < DIVERGED_RMSE
        ]

        best = (
            min(
                converged_rows,
                key=lambda r: r["val_rmse"]
            )
            if converged_rows
            else None
        )

        report["B_tuning_gru"] = {
            "grid": rows,
            "chosen_by_validation": best,
            "converged_candidates": len(converged_rows),
            "total_candidates": len(rows)
        }

        if best is None:
            print(
                "WARNING: All GRU tuning candidates "
                "failed to converge."
            )
        else:
            print(
                f"Best GRU configuration: {best}"
            )

        save(report)

    if "C" in args.parts:
        print(
            "=== Part C: 5-fold "
            "cross-validated calibration (GRU) ==="
        )

        oof_y = []
        oof_mu = []
        oof_sd = []

        expected_units = set(units_tr)
        validation_seen = set()

        for fold in range(1, 6):
            t0 = time.time()

            train_file = (
                FOLD_DIR
                / f"fold_{fold}_train_units.csv"
            )

            validation_file = (
                FOLD_DIR
                / f"fold_{fold}_validation_units.csv"
            )

            if not train_file.is_file():
                raise FileNotFoundError(train_file)

            if not validation_file.is_file():
                raise FileNotFoundError(validation_file)

            fit_units = set(
                pd.read_csv(train_file)["unit_id"]
            )

            out_units = set(
                pd.read_csv(validation_file)["unit_id"]
            )

            if not fit_units or not out_units:
                raise ValueError(
                    f"Fold {fold} has an empty "
                    "training or validation group."
                )

            if fit_units & out_units:
                raise ValueError(
                    f"Fold {fold} has overlapping "
                    "training and validation engines."
                )

            if fit_units | out_units != expected_units:
                raise ValueError(
                    f"Fold {fold} does not cover "
                    "exactly the training engines."
                )

            if validation_seen & out_units:
                raise ValueError(
                    f"Fold {fold} repeats engines "
                    "already used for OOF validation."
                )

            validation_seen.update(out_units)

            fit_mask = np.isin(
                units_tr,
                list(fit_units)
            )

            out_mask = np.isin(
                units_tr,
                list(out_units)
            )

            if not fit_mask.any() or not out_mask.any():
                raise ValueError(
                    f"Fold {fold} has no matching "
                    "training or validation windows."
                )

            trainer = train_one(
                Xtr[fit_mask],
                ytr[fit_mask],
                units_tr[fit_mask],
                "gru",
                42,
                args.epochs
            )

            res = mc(
                trainer,
                Xtr[out_mask]
            )

            oof_y.append(ytr[out_mask])
            oof_mu.append(res["rul_mean"])
            oof_sd.append(res["rul_std"])

            print(
                f"fold {fold}: out-of-fold RMSE "
                f"{rmse(ytr[out_mask], res['rul_mean']):.2f} "
                f"({time.time() - t0:.0f} s)"
            )

        if validation_seen != expected_units:
            raise ValueError(
                "The five validation folds do not "
                "cover every training engine exactly once."
            )

        y, mu, sd = map(
            np.concatenate,
            (oof_y, oof_mu, oof_sd)
        )

        k = cal.fit_prob_std_scale(
            y,
            mu,
            sd
        )

        q = cal.fit_conformal_q(
            y,
            mu,
            cal.calibrated_sigma(sd, k)
        )

        params = {
            "prob_std_scale": round(k, 4),
            "conformal_q": round(q, 4),
            "alpha": cal.ALPHA,
            "horizon": cal.HORIZON,
            "std_floor": cal.STD_FLOOR,
            "fitted_on": (
                "5-fold cross-validated OOF predictions "
                "on the training engines "
                f"({len(y)} windows)"
            )
        }

        prod = SequenceRULTrainer.load(
            str(PROJECT_ROOT / "models" / "gru_rul.pt")
        )

        v = mc(prod, Xv)
        t = mc(prod, Xt)

        t_last = {
            key: np.asarray(val)[last]
            for key, val in t.items()
        }

        from calibrate_uncertainty import _report

        rep = {
            "params": params
        }

        for label, yy, out in (
            ("validation", yv, v),
            ("test_all_cycles", yt, t),
            ("test_last_cycle", yt[last], t_last)
        ):
            rep[label] = {
                "before": _report(yy, out),
                "after": _report(
                    yy,
                    out,
                    params
                )
            }

            b = rep[label]["before"]
            a = rep[label]["after"]

            print(
                f"{label:16s} "
                f"coverage "
                f"{b['pi90_coverage']:.3f} -> "
                f"{a['pi90_coverage']:.3f} | "
                f"width "
                f"{b['pi90_mean_width']:.1f} -> "
                f"{a['pi90_mean_width']:.1f} | "
                f"Brier "
                f"{b['failure_prob_brier']:.4f} -> "
                f"{a['failure_prob_brier']:.4f}"
            )

        report[
            "C_cross_validated_calibration_gru"
        ] = rep

        table = (
            json.loads(
                cal.CALIBRATION_PATH.read_text()
            )
            if cal.CALIBRATION_PATH.is_file()
            else {"models": {}}
        )

        table.setdefault("models", {})
        table["models"]["gru"] = params

        table["gru_method"] = (
            "5-fold cross-validated "
            "(out-of-fold, training engines)"
        )

        table["updated_at"] = (
            datetime.now(timezone.utc)
            .isoformat(timespec="seconds")
        )

        cal.CALIBRATION_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        cal.CALIBRATION_PATH.write_text(
            json.dumps(table, indent=2),
            encoding="utf-8"
        )

        save(report)

    print(
        f"Saved {RESULTS.relative_to(PROJECT_ROOT)}"
    )


if __name__ == "__main__":
    main()
