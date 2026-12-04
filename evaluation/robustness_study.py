"""Robustness study for the RUL models (reviewer feedback, Dec 2026).

The reviewer noted three weaknesses of the original training (src/train.py):
  1. one seed only,
  2. no hyperparameter tuning,
  3. the validation engines were used both for early stopping AND for choosing the model.

This script answers all three WITHOUT touching the 100 test engines during any choice:

* Early stopping uses an INNER split of the training engines (15 % of them, split by engine),
  so the 20 validation engines are used only to compare models / settings.
* Part A - seeds: GRU and LSTM are trained with 3 seeds; mean +/- std is reported.
* Part B - tuning: a small GRU grid (hidden size x dropout), chosen on validation RMSE only.
* Part C - cross-validated calibration: the GRU is retrained on each of the 5 engine-level
  folds in data/splits/group_kfold/. The out-of-fold predictions on 80 engines (instead of 20
  validation engines) are used to fit the interval and failure-probability calibration
  (src/calibration.py), which is then applied to the production GRU (models/gru_rul.pt).

The production model files are NOT replaced. Outputs:
  evaluation/results/robustness_study.json
  artifacts/calibration.json  (Part C, "gru" entry, method "5-fold cross-validated")

Run (about 1 h on a laptop CPU):  python evaluation/robustness_study.py [--parts A B C] [--epochs 35]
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

import calibration as cal  # noqa: E402
from models.rul import DLTrainConfig, SequenceRULTrainer  # noqa: E402
from train import _build_splits, _last_cycle_indices  # noqa: E402

RESULTS = PROJECT_ROOT / "evaluation" / "results" / "robustness_study.json"
FOLD_DIR = PROJECT_ROOT / "data" / "splits" / "group_kfold"
SEEDS = (42, 43, 44)
GRID = ({"hidden_dim": 32, "dropout": 0.25}, {"hidden_dim": 64, "dropout": 0.25},
        {"hidden_dim": 128, "dropout": 0.25}, {"hidden_dim": 64, "dropout": 0.10})
MC_SAMPLES = 30


def rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(p)) ** 2)))


def inner_split(units: np.ndarray, seed: int):
    """Hold out 15 % of the given TRAINING engines for early stopping (never validation/test)."""
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    fit_idx, stop_idx = next(gss.split(units, groups=units))
    return fit_idx, stop_idx


def train_one(X, y, units, arch, seed, epochs, hidden_dim=64, dropout=0.25):
    fit_idx, stop_idx = inner_split(units, seed)
    cfg = DLTrainConfig(arch=arch, input_dim=X.shape[-1], hidden_dim=hidden_dim, dropout=dropout,
                        epochs=epochs, patience=6, mc_samples=MC_SAMPLES, seed=seed)
    trainer = SequenceRULTrainer(cfg)
    trainer.fit(X[fit_idx], y[fit_idx], X[stop_idx], y[stop_idx])
    return trainer


def mc(trainer, X):
    import torch
    torch.manual_seed(0)
    return trainer.predict_with_uncertainty(X, n_samples=MC_SAMPLES)


DIVERGED_RMSE = 30.0  # a run whose validation RMSE stays above this only predicts the mean (did not train)


def summarise(rows, keys):
    """mean +/- std over the runs that trained; runs stuck at the mean are counted and listed, not averaged."""
    ok = [r for r in rows if r["val_rmse"] < DIVERGED_RMSE]
    out = {"runs_total": len(rows), "runs_converged": len(ok),
           "all_runs": [{k: round(float(v), 3) for k, v in r.items()} for r in rows]}
    rows = ok
    for key in keys:
        values = np.array([r[key] for r in rows], dtype=float)
        out[key] = {"mean": round(float(values.mean()), 3), "std": round(float(values.std(ddof=1)), 3)
                    if len(values) > 1 else 0.0, "runs": [round(float(v), 3) for v in values]}
    return out


def save(report):
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parts", nargs="+", default=["C", "A", "B"], choices=["A", "B", "C"])
    parser.add_argument("--epochs", type=int, default=35)
    args = parser.parse_args()

    sp = _build_splits()
    Xtr, ytr = sp["train"]["X"], sp["train"]["y"]
    units_tr = sp["train"]["meta"]["unit_id"].to_numpy()
    Xv, yv = sp["validation"]["X"], sp["validation"]["y"]
    Xt, yt = sp["test"]["X"], sp["test"]["y"]
    last = _last_cycle_indices(sp["test"]["meta"])

    report = json.loads(RESULTS.read_text()) if RESULTS.is_file() else {}
    report["setup"] = {"early_stopping": "inner 15 % of training engines (GroupShuffleSplit by engine)",
                       "selection": "validation engines only", "test": "reported only, never used to choose",
                       "epochs": args.epochs, "mc_samples": MC_SAMPLES}

    def evaluate(trainer):
        v, t = mc(trainer, Xv), mc(trainer, Xt)
        return {"val_rmse": rmse(yv, v["rul_mean"]), "test_all_rmse": rmse(yt, t["rul_mean"]),
                "test_last_rmse": rmse(yt[last], t["rul_mean"][last])}

    if "C" in args.parts:  # ---------------------------------------------- cross-validated calibration
        print("=== Part C: 5-fold cross-validated calibration (GRU) ===")
        oof_y, oof_mu, oof_sd = [], [], []
        for fold in range(1, 6):
            t0 = time.time()
            fit_units = set(pd.read_csv(FOLD_DIR / f"fold_{fold}_train_units.csv")["unit_id"])
            out_units = set(pd.read_csv(FOLD_DIR / f"fold_{fold}_validation_units.csv")["unit_id"])
            fit_mask = np.isin(units_tr, list(fit_units))
            out_mask = np.isin(units_tr, list(out_units))
            trainer = train_one(Xtr[fit_mask], ytr[fit_mask], units_tr[fit_mask], "gru", 42, args.epochs)
            res = mc(trainer, Xtr[out_mask])
            oof_y.append(ytr[out_mask]); oof_mu.append(res["rul_mean"]); oof_sd.append(res["rul_std"])
            print(f"fold {fold}: out-of-fold RMSE {rmse(ytr[out_mask], res['rul_mean']):.2f} ({time.time() - t0:.0f} s)")
        y, mu, sd = map(np.concatenate, (oof_y, oof_mu, oof_sd))
        k = cal.fit_prob_std_scale(y, mu, sd)
        q = cal.fit_conformal_q(y, mu, cal.calibrated_sigma(sd, k))
        params = {"prob_std_scale": round(k, 4), "conformal_q": round(q, 4), "alpha": cal.ALPHA, "horizon": cal.HORIZON,
                  "std_floor": cal.STD_FLOOR,
                  "fitted_on": f"5-fold cross-validated out-of-fold predictions on the 80 training engines ({len(y)} windows)"}
        # apply to the PRODUCTION GRU and report validation + test (test is not used to fit anything)
        prod = SequenceRULTrainer.load(str(PROJECT_ROOT / "models" / "gru_rul.pt"))
        v, t = mc(prod, Xv), mc(prod, Xt)
        t_last = {key: np.asarray(val)[last] for key, val in t.items()}
        from calibrate_uncertainty import _report
        rep = {"params": params}
        for label, yy, out in (("validation", yv, v), ("test_all_cycles", yt, t), ("test_last_cycle", yt[last], t_last)):
            rep[label] = {"before": _report(yy, out), "after": _report(yy, out, params)}
            b, a = rep[label]["before"], rep[label]["after"]
            print(f"{label:16s} coverage {b['pi90_coverage']:.3f} -> {a['pi90_coverage']:.3f} | width "
                  f"{b['pi90_mean_width']:.1f} -> {a['pi90_mean_width']:.1f} | Brier {b['failure_prob_brier']:.4f} -> "
                  f"{a['failure_prob_brier']:.4f}")
        report["C_cross_validated_calibration_gru"] = rep
        table = json.loads(cal.CALIBRATION_PATH.read_text()) if cal.CALIBRATION_PATH.is_file() else {"models": {}}
        table["models"]["gru"] = params
        table["gru_method"] = "5-fold cross-validated (out-of-fold, 80 training engines)"
        table["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cal.CALIBRATION_PATH.write_text(json.dumps(table, indent=2), encoding="utf-8")
        save(report)

    if "A" in args.parts:  # ---------------------------------------------- seeds
        print("=== Part A: 3 seeds, early stopping on an inner training split ===")
        part = {}
        for arch in ("gru", "lstm"):
            rows = []
            for seed in SEEDS:
                t0 = time.time()
                rows.append(evaluate(train_one(Xtr, ytr, units_tr, arch, seed, args.epochs)))
                print(f"{arch} seed {seed}: {rows[-1]} ({time.time() - t0:.0f} s)")
            part[arch] = summarise(rows, ["val_rmse", "test_all_rmse", "test_last_rmse"])
        report["A_seeds"] = part
        save(report)

    if "B" in args.parts:  # ---------------------------------------------- small tuning grid
        print("=== Part B: GRU grid, chosen on validation RMSE only ===")
        rows = []
        for params in GRID:
            t0 = time.time()
            res = evaluate(train_one(Xtr, ytr, units_tr, "gru", 42, args.epochs, **params))
            rows.append(dict(params, **{k: round(v, 3) for k, v in res.items()}))
            print(f"{params}: {res} ({time.time() - t0:.0f} s)")
        best = min(rows, key=lambda r: r["val_rmse"])
        report["B_tuning_gru"] = {"grid": rows, "chosen_by_validation": best}
        save(report)
    print(f"Saved {RESULTS.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
