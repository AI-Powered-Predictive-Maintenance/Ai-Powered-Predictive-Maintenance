"""Local stand-in for the HexaMind FastAPI backend.

Used by the Streamlit UI when the real API (Stage 4, section 6) is not reachable, so the
dashboard can be developed, demoed and screenshotted before the backend is finished.

Every public method returns the SAME JSON shape as the matching Stage 4 endpoint, so the
UI code does not care which backend it talks to. Nothing here is fake data:

* Machines are the 100 official FD001 test engines (data/raw/test_FD001.txt).
* RUL comes from the selected production model (models/gru_rul.pt) with Monte-Carlo
  dropout, which gives rul_low / rul_high (90 % interval).
* failure_probability = P(true RUL <= 30 cycles) under a normal approximation of the
  MC-dropout distribution (30 cycles is the anomaly label used in Stages 3-4).
* The 90 % interval and the std behind failure_probability are calibrated on the validation
  engines (src/calibration.py, artifacts/calibration.json).
* Explanations come from xai/explainer.py: Integrated Gradients on the GRU itself (default,
  so the explanation matches the displayed RUL), plus exact TreeSHAP and a LIME surrogate on
  the XGBoost baseline for comparison (labelled as XGBoost).
* anomaly_score comes from the Autoencoder (src/anomaly.py, results/autoencoder/); it is None
  only when the autoencoder has not been trained.

UI state that the backend would keep in PostgreSQL (alert status history, thresholds,
threshold changes, maintenance actions) is kept in data/ui_state/state.json.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from features import WINDOW, create_features  # noqa: E402
from alert_logic import (ANOMALY_RUL, SEVERITY_RANK, classify as classify_severity, failure_probability,  # noqa: E402,F401
                         validate_threshold)
from preprocessing import load_data, RUL_CAP  # noqa: E402
from serving import load_artifacts  # noqa: E402
import calibration  # noqa: E402
from anomaly import AnomalyScorer  # noqa: E402

CACHE_DIR = ROOT / "data" / "ui_cache"
STATE_FILE = ROOT / "data" / "ui_state" / "state.json"
GRU_PATH = ROOT / "models" / "gru_rul.pt"
XGB_PATH = ROOT / "models" / "xgboost_rul.json"
MC_SAMPLES = 30
CYCLE_HOURS = 1  # each replayed engine cycle is shown as one hour
LOCAL_USER = {"user_id": 0, "username": "local.engineer", "role": "engineer"}

DEFAULT_THRESHOLDS = [
    # lower RUL is worse
    {"threshold_id": 1, "machine_id": None, "sensor_type": None, "metric": "rul",
     "warning_value": 60.0, "critical_value": 30.0},
    # higher probability is worse
    {"threshold_id": 2, "machine_id": None, "sensor_type": None, "metric": "failure_probability",
     "warning_value": 0.30, "critical_value": 0.60},
    # higher anomaly score is worse (0.5 = autoencoder operating threshold)
    {"threshold_id": 3, "machine_id": None, "sensor_type": None, "metric": "anomaly_score",
     "warning_value": 0.60, "critical_value": 0.85},
]


class ApiError(Exception):
    """Mirrors the Stage 4 error envelope {"error": {"code", "message", "details"}}."""

    def __init__(self, status: int, code: str, message: str):
        super().__init__(f"{status} {code}: {message}")
        self.status = status
        self.code = code
        self.message = message


def _iso(ts: datetime) -> str:
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class LocalBackend:
    mode = "local"
    fallback_reason = None  # set by api_client.get_client when the API URL was not reachable

    def __init__(self, root: Path = ROOT, anchor: datetime | None = None):
        self.root = root
        self._lock = threading.Lock()
        self.anchor = (anchor or datetime.now(timezone.utc)).replace(minute=0, second=0, microsecond=0)
        self.artifacts = load_artifacts()
        self.feature_order = list(self.artifacts["model_feature_columns"])
        _, test_raw, rul = load_data()
        self.raw = test_raw.sort_values(["unit_id", "cycle"]).reset_index(drop=True)
        value_cols = [c for c in self.raw.columns if c.startswith(("sensor_", "setting_"))]
        self.raw[value_cols] = self.raw[value_cols].astype("float64")
        last = self.raw.groupby("unit_id")["cycle"].max()
        self.true_rul_last = {int(u): float(min(r, RUL_CAP)) for u, r in zip(last.index, rul["RUL"])}
        self.last_cycle = {int(u): int(c) for u, c in last.items()}
        self.features = self._load_features()
        self._gru = None
        self._xgb = None
        self._explainer = None
        self._ig = None
        self.anomaly = AnomalyScorer.try_load()
        self.predictions = self._load_or_build_predictions()
        self._state = self._load_state()
        self._rebuild_alerts()

    # ------------------------------------------------------------------ models
    @property
    def gru(self):
        if self._gru is None:
            from models.rul import SequenceRULTrainer
            self._gru = SequenceRULTrainer.load(str(GRU_PATH))
        return self._gru

    @property
    def xgb(self):
        if self._xgb is None:
            from models.rul import XGBoostRULModel
            self._xgb = XGBoostRULModel.load(str(XGB_PATH))
        return self._xgb

    @property
    def explainer(self):
        """xai/explainer.py (SHAP + LIME) on the XGBoost point model."""
        if self._explainer is None:
            from xai.explainer import RULExplainer
            train_path = self.root / "data" / "features" / "train_features.csv"
            bg = pd.read_csv(train_path, usecols=self.feature_order) if train_path.is_file() else self.features
            self._explainer = RULExplainer(self.xgb.point_model, self.feature_order,
                                           bg[self.feature_order].to_numpy(dtype="float32"))
        return self._explainer

    @property
    def ig_explainer(self):
        """Integrated Gradients on the GRU (the model behind the displayed RUL)."""
        if self._ig is None:
            from xai.explainer import SequenceIGExplainer
            train_path = self.root / "data" / "features" / "train_features.csv"
            bg = pd.read_csv(train_path, usecols=self.feature_order) if train_path.is_file() else self.features
            self._ig = SequenceIGExplainer(self.gru.model, self.feature_order,
                                           bg[self.feature_order].mean().to_numpy(dtype="float32"), seq_len=WINDOW)
        return self._ig

    def _mc_predict(self, sequences: np.ndarray) -> dict[str, np.ndarray]:
        import torch
        model = self.gru  # load first: loading re-seeds torch
        torch.manual_seed(0)  # reproducible MC-dropout samples
        return calibration.apply(model.predict_with_uncertainty(sequences, n_samples=MC_SAMPLES), "gru")

    def _anomaly_scores(self, feats: pd.DataFrame):
        if self.anomaly is None:
            return [None] * len(feats)
        return [round(float(v), 4) for v in self.anomaly.score_vectors(feats[self.anomaly.features].to_numpy("float32"))]

    # ------------------------------------------------------------------ data prep
    def _scale(self, raw_unit: pd.DataFrame) -> pd.DataFrame:
        cols = self.artifacts["remaining_scale_columns"]
        out = raw_unit[["unit_id", "cycle"] + cols].copy()
        out[cols] = self.artifacts["scaler"].transform(raw_unit[cols].astype("float64"))
        return out

    def _load_features(self) -> pd.DataFrame:
        path = self.root / "data" / "features" / "test_features.csv"
        if path.is_file():
            return pd.read_csv(path)
        scaled = self._scale(self.raw)
        return create_features(scaled)

    def _sequences_for_unit(self, feats: pd.DataFrame):
        values = feats[self.feature_order].to_numpy(dtype="float32")
        cycles = feats["cycle"].to_numpy()
        seqs, ends = [], []
        for end in range(WINDOW - 1, len(feats)):
            seqs.append(values[end - WINDOW + 1:end + 1])
            ends.append(int(cycles[end]))
        return np.stack(seqs), ends

    def _model_fingerprint(self) -> str:
        h = hashlib.sha1()
        for p in (GRU_PATH, self.root / "data" / "features" / "test_features.csv", calibration.CALIBRATION_PATH,
                  self.root / "results" / "autoencoder" / "config.json"):
            if p.is_file():
                h.update(str(p.stat().st_size).encode())
                h.update(str(int(p.stat().st_mtime)).encode())
        h.update(f"{MC_SAMPLES}".encode())
        return h.hexdigest()[:12]

    def _load_or_build_predictions(self) -> pd.DataFrame:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tag = self._model_fingerprint()
        path = CACHE_DIR / f"gru_predictions_{tag}.csv"
        if path.is_file():
            return pd.read_csv(path)
        rows = []
        for unit, feats in self.features.sort_values(["unit_id", "cycle"]).groupby("unit_id"):
            seqs, ends = self._sequences_for_unit(feats)
            res = self._mc_predict(seqs)
            anomaly = self._anomaly_scores(feats.iloc[WINDOW - 1:])
            for i, cyc in enumerate(ends):
                rows.append((int(unit), cyc, float(res["rul_mean"][i]), float(res["rul_std"][i]),
                             float(res["rul_lower"][i]), float(res["rul_upper"][i]), anomaly[i]))
        df = pd.DataFrame(rows, columns=["unit_id", "cycle", "rul", "rul_std", "rul_low", "rul_high", "anomaly_score"])
        df["failure_probability"] = [failure_probability(m, s) for m, s in zip(df["rul"], df["rul_std"])]
        df.to_csv(path, index=False)
        return df

    # ------------------------------------------------------------------ state
    def _load_state(self) -> dict:
        if STATE_FILE.is_file():
            state = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            known = {t["metric"] for t in state.get("thresholds", [])}
            now = _iso(self.anchor)
            state.setdefault("thresholds", []).extend(dict(t, updated_by=None, updated_at=now)
                                                      for t in DEFAULT_THRESHOLDS if t["metric"] not in known)
        else:
            now = _iso(self.anchor)
            state = {
                "thresholds": [dict(t, updated_by=None, updated_at=now) for t in DEFAULT_THRESHOLDS],
                "threshold_changes": [],
                "alert_history": {},  # alert_id -> list of status rows (user actions only)
                "maintenance_actions": [],
            }
        return state

    def _save_state(self):
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        STATE_FILE.write_text(json.dumps(self._state, indent=2), encoding="utf-8")

    def reset_state(self):
        with self._lock:
            if STATE_FILE.is_file():
                STATE_FILE.unlink()
            self._state = self._load_state()
            self._rebuild_alerts()

    # ------------------------------------------------------------------ helpers
    def _ts(self, unit: int, cycle: int) -> datetime:
        return self.anchor - timedelta(hours=CYCLE_HOURS * (self.last_cycle[unit] - cycle))

    @staticmethod
    def _pid(unit: int, cycle: int) -> int:
        return unit * 1000 + cycle

    @staticmethod
    def _unpid(prediction_id: int):
        return prediction_id // 1000, prediction_id % 1000

    def _check_machine(self, machine_id: int) -> int:
        unit = int(machine_id)
        if unit not in self.last_cycle:
            raise ApiError(404, "MACHINE_NOT_FOUND", f"machine {machine_id} does not exist")
        return unit

    def _threshold_for(self, metric: str) -> dict:
        return next(t for t in self._state["thresholds"] if t["metric"] == metric)

    def classify(self, rul: float, prob: float, anomaly_score: float | None = None) -> str:
        values = {"rul": rul, "failure_probability": prob, "anomaly_score": anomaly_score}
        return classify_severity(values, self._state["thresholds"])

    @staticmethod
    def _anomaly_of(row):
        value = getattr(row, "anomaly_score", None)
        return None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)

    def _prediction_dict(self, row) -> dict:
        unit, cycle = int(row.unit_id), int(row.cycle)
        anomaly = self._anomaly_of(row)
        sev = self.classify(row.rul, row.failure_probability, anomaly)
        return {
            "prediction_id": self._pid(unit, cycle),
            "machine_id": unit,
            "model_id": 1,
            "model_name": "GRU-RUL",
            "predicted_at": _iso(self._ts(unit, cycle)),
            "cycle": cycle,
            "rul": round(float(row.rul), 2),
            "rul_low": round(float(row.rul_low), 2),
            "rul_high": round(float(row.rul_high), 2),
            "failure_probability": round(float(row.failure_probability), 4),
            "anomaly_score": anomaly,
            "severity": sev,
            "explanation_ref": None if sev == "normal" else f"ig/gru/{self._pid(unit, cycle)}",
        }

    def _rebuild_alerts(self):
        """One alert per machine each time severity rises (normal->warning, ->critical)."""
        alerts = {}
        for unit, grp in self.predictions.groupby("unit_id"):
            prev = "normal"
            for row in grp.itertuples(index=False):
                sev = self.classify(row.rul, row.failure_probability, self._anomaly_of(row))
                if SEVERITY_RANK[sev] > SEVERITY_RANK[prev]:
                    aid = int(unit) * 10 + SEVERITY_RANK[sev]
                    msg = (f"Engine {int(unit):03d}: predicted RUL {row.rul:.0f} cycles "
                           f"(range {row.rul_low:.0f}-{row.rul_high:.0f}), failure probability "
                           f"{row.failure_probability:.0%} -> {sev.upper()}")
                    alerts[aid] = {
                        "alert_id": aid, "machine_id": int(unit),
                        "prediction_id": self._pid(int(unit), int(row.cycle)),
                        "severity": sev, "message": msg,
                        "created_at": _iso(self._ts(int(unit), int(row.cycle))),
                    }
                prev = sev if SEVERITY_RANK[sev] > SEVERITY_RANK[prev] else prev
        self._alerts = alerts

    def _alert_view(self, alert: dict) -> dict:
        hist = self._alert_history_rows(alert["alert_id"])
        last = hist[-1]
        ack = next((h for h in hist if h["status"] == "acknowledged"), None)
        return dict(alert, status=last["status"],
                    acknowledged_by=ack["changed_by"] if ack else None,
                    acknowledged_at=ack["changed_at"] if ack else None)

    def _alert_history_rows(self, alert_id: int) -> list[dict]:
        alert = self._alerts[alert_id]
        rows = [{"history_id": alert_id * 100, "alert_id": alert_id, "status": "new",
                 "changed_by": None, "changed_at": alert["created_at"], "note": None}]
        rows += self._state["alert_history"].get(str(alert_id), [])
        return rows

    def _get_alert(self, alert_id: int) -> dict:
        if int(alert_id) not in self._alerts:
            raise ApiError(404, "ALERT_NOT_FOUND", f"alert {alert_id} does not exist")
        return self._alerts[int(alert_id)]

    def _add_status(self, alert_id: int, status: str, note: str | None = None):
        rows = self._state["alert_history"].setdefault(str(alert_id), [])
        rows.append({"history_id": alert_id * 100 + len(rows) + 1, "alert_id": alert_id,
                     "status": status, "changed_by": LOCAL_USER["username"],
                     "changed_at": _iso(datetime.now(timezone.utc)), "note": note})
        self._save_state()

    @staticmethod
    def _page(items: list, page: int = 1, page_size: int = 20) -> dict:
        page_size = max(1, min(int(page_size), 100))
        page = max(1, int(page))
        start = (page - 1) * page_size
        return {"items": items[start:start + page_size], "page": page,
                "page_size": page_size, "total": len(items)}

    # ================================================================ endpoints
    def health(self) -> dict:
        return {"status": "ok", "database": "local-json", "mlflow": "not-used",
                "version": "local-ui-backend", "mode": "local"}

    def me(self) -> dict:
        return dict(LOCAL_USER)

    # GET /machines
    def list_machines(self, status: str | None = None, page: int = 1, page_size: int = 100) -> dict:
        latest = self.predictions.sort_values("cycle").groupby("unit_id").tail(1)
        open_counts: dict[int, int] = {}
        for a in self._alerts.values():
            if self._alert_view(a)["status"] != "closed":
                open_counts[a["machine_id"]] = open_counts.get(a["machine_id"], 0) + 1
        maint = {m["machine_id"] for m in self._state["maintenance_actions"]}
        items = []
        for row in latest.sort_values("unit_id").itertuples(index=False):
            unit = int(row.unit_id)
            st = "maintenance" if unit in maint and open_counts.get(unit, 0) == 0 else "running"
            if status and st != status:
                continue
            items.append({
                "machine_id": unit, "name": f"Engine-{unit:03d}", "status": st,
                "latest_rul": round(float(row.rul), 1),
                "latest_rul_low": round(float(row.rul_low), 1),
                "latest_rul_high": round(float(row.rul_high), 1),
                "latest_failure_probability": round(float(row.failure_probability), 4),
                "latest_anomaly_score": self._anomaly_of(row),
                "latest_severity": self.classify(row.rul, row.failure_probability, self._anomaly_of(row)),
                "open_alerts": open_counts.get(unit, 0),
                "cycles_observed": self.last_cycle[unit],
                "last_seen": _iso(self.anchor),
            })
        return self._page(items, page, page_size)

    # GET /machines/{id}
    def get_machine(self, machine_id: int) -> dict:
        unit = self._check_machine(machine_id)
        row = self.predictions[self.predictions.unit_id == unit].sort_values("cycle").iloc[-1]
        raw_last = self.raw[self.raw.unit_id == unit].iloc[-1]
        readings = {c: float(raw_last[c]) for c in self.raw.columns if c.startswith(("sensor_", "setting_"))}
        return {
            "machine": {"machine_id": unit, "name": f"Engine-{unit:03d}", "status": "running",
                        "installed_at": _iso(self._ts(unit, 1)), "model": "C-MAPSS FD001 turbofan"},
            "latest_prediction": self._prediction_dict(row),
            "latest_readings": readings,
            "label_rul_at_last_cycle": self.true_rul_last[unit],  # local mode only (evaluation aid)
        }

    # GET /machines/{id}/predictions
    def get_predictions(self, machine_id: int, page: int = 1, page_size: int = 100,
                        **_filters) -> dict:
        unit = self._check_machine(machine_id)
        rows = self.predictions[self.predictions.unit_id == unit].sort_values("cycle")
        items = [self._prediction_dict(r) for r in rows.itertuples(index=False)]
        return self._page(items, page, page_size)

    # POST /machines/{id}/predictions (latest window)
    def create_prediction(self, machine_id: int, window_size: int = 59) -> dict:
        unit = self._check_machine(machine_id)
        row = self.predictions[self.predictions.unit_id == unit].sort_values("cycle").iloc[-1]
        pred = self._prediction_dict(row)
        alert = next((self._alert_view(a) for a in self._alerts.values()
                      if a["prediction_id"] == pred["prediction_id"]), None)
        return dict(pred, alert=alert)

    # GET /machines/{id}/sensor-logs
    def get_sensor_logs(self, machine_id: int, sensor_type: str | None = None,
                        page: int = 1, page_size: int = 100, **_filters) -> dict:
        unit = self._check_machine(machine_id)
        data = self.raw[self.raw.unit_id == unit]
        cols = [sensor_type] if sensor_type else [c for c in data.columns if c.startswith(("sensor_", "setting_"))]
        items = []
        for r in data.itertuples(index=False):
            ts = _iso(self._ts(unit, int(r.cycle)))
            for c in cols:
                items.append({"machine_id": unit, "sensor_type": c, "value": float(getattr(r, c)),
                              "timestamp": ts, "cycle": int(r.cycle)})
        return self._page(items, page, page_size)

    def sensor_history(self, machine_id: int, sensors=None) -> pd.DataFrame:
        """Convenience (local only): wide raw history, one row per cycle."""
        unit = self._check_machine(machine_id)
        df = self.raw[self.raw.unit_id == unit].copy()
        df["timestamp"] = [self._ts(unit, int(c)) for c in df["cycle"]]
        return df

    # GET /predictions/{id}
    def get_prediction(self, prediction_id: int) -> dict:
        unit, cycle = self._unpid(int(prediction_id))
        rows = self.predictions[(self.predictions.unit_id == unit) & (self.predictions.cycle == cycle)]
        if rows.empty:
            raise ApiError(404, "PREDICTION_NOT_FOUND", f"prediction {prediction_id} does not exist")
        pred = self._prediction_dict(next(rows.itertuples(index=False)))
        alert = next((a["alert_id"] for a in self._alerts.values() if a["prediction_id"] == prediction_id), None)
        return dict(pred, alert_id=alert)

    # GET /predictions/{id}/explanation
    def get_explanation(self, prediction_id: int, method: str = "ig", top_k: int = 3) -> dict:
        if method not in ("ig", "shap", "lime"):
            raise ApiError(422, "VALIDATION_ERROR", "method must be ig, shap or lime")
        unit, cycle = self._unpid(int(prediction_id))
        unit_feats = self.features[self.features.unit_id == unit].sort_values("cycle")
        row = unit_feats[unit_feats.cycle == cycle]
        if row.empty:
            raise ApiError(404, "PREDICTION_NOT_FOUND", f"prediction {prediction_id} does not exist")
        if method == "ig":
            upto = unit_feats[unit_feats.cycle <= cycle].tail(WINDOW)
            if len(upto) < WINDOW:
                raise ApiError(404, "PREDICTION_NOT_FOUND", f"prediction {prediction_id} does not exist")
            out = self.ig_explainer.explain(upto[self.feature_order].to_numpy(dtype="float32"), top_k=top_k)
        else:
            x = row[self.feature_order].to_numpy(dtype="float32")[0]
            out = self.explainer.explain(x, method=method, top_k=top_k)
        return dict(out, prediction_id=int(prediction_id), prediction_model="gru")

    # POST /machines/{id}/simulations
    def simulate(self, machine_id: int, adjustments: list[dict], roi: dict | None = None,
                 apply_last_cycles: int = WINDOW) -> dict:
        unit = self._check_machine(machine_id)
        allowed = set(self.artifacts["remaining_scale_columns"])
        for adj in adjustments:
            if adj.get("sensor_type") not in allowed:
                raise ApiError(422, "VALIDATION_ERROR", f"unknown or unused sensor_type {adj.get('sensor_type')!r}")
            if adj.get("mode") not in ("set", "offset", "scale"):
                raise ApiError(422, "VALIDATION_ERROR", "mode must be set, offset or scale")
        base_raw = self.raw[self.raw.unit_id == unit].tail(WINDOW * 2 - 1).reset_index(drop=True)
        sim_raw = base_raw.copy()
        idx = sim_raw.index[-apply_last_cycles:]
        for adj in adjustments:
            col, mode, val = adj["sensor_type"], adj["mode"], float(adj["value"])
            if mode == "set":
                sim_raw.loc[idx, col] = val
            elif mode == "offset":
                sim_raw.loc[idx, col] = sim_raw.loc[idx, col] + val
            else:
                sim_raw.loc[idx, col] = sim_raw.loc[idx, col] * val
        results = self._predict_raw_windows([base_raw, sim_raw])
        baseline, simulated = results
        out = {
            "machine_id": unit,
            "baseline": baseline,
            "simulated": simulated,
            "delta": {"rul": round(simulated["rul"] - baseline["rul"], 2),
                      "failure_probability": round(simulated["failure_probability"]
                                                   - baseline["failure_probability"], 4),
                      "anomaly_score": (round(simulated["anomaly_score"] - baseline["anomaly_score"], 4)
                                        if None not in (simulated["anomaly_score"], baseline["anomaly_score"])
                                        else None)},
            "stored": False,
        }
        if roi:
            from reports.roi import roi_breakdown
            out["roi"] = roi_breakdown(**roi)
            out["roi_savings"] = out["roi"]["net_savings"]
        return out

    def _predict_raw_windows(self, raw_frames: list[pd.DataFrame]) -> list[dict]:
        seqs, anomalies = [], []
        for frame in raw_frames:
            feats = create_features(self._scale(frame))
            seqs.append(feats[self.feature_order].to_numpy(dtype="float32")[-WINDOW:])
            anomalies.append(self._anomaly_scores(feats.tail(1))[0])
        out = []
        for seq, anomaly in zip(seqs, anomalies):  # one call per window -> identical MC-dropout noise
            res = self._mc_predict(seq[None, ...])
            m, s = float(res["rul_mean"][0]), float(res["rul_std"][0])
            p = failure_probability(m, s)
            out.append({"rul": round(m, 2), "rul_low": round(float(res["rul_lower"][0]), 2),
                        "rul_high": round(float(res["rul_upper"][0]), 2),
                        "failure_probability": round(p, 4), "anomaly_score": anomaly,
                        "severity": self.classify(m, p, anomaly)})
        return out

    def sensitivity(self, machine_id: int, step_fraction: float = 0.10,
                    apply_last_cycles: int = WINDOW) -> list[dict]:
        """RUL change when each sensor is shifted -/+ step_fraction of its training range."""
        unit = self._check_machine(machine_id)
        cols = [c for c in self.artifacts["remaining_scale_columns"] if c.startswith("sensor_")]
        scaler = self.artifacts["scaler"]
        rng = dict(zip(self.artifacts["remaining_scale_columns"], scaler.data_max_ - scaler.data_min_))
        base_raw = self.raw[self.raw.unit_id == unit].tail(WINDOW * 2 - 1).reset_index(drop=True)
        frames, meta = [base_raw], []
        for c in cols:
            for sign in (-1, 1):
                f = base_raw.copy()
                ix = f.index[-apply_last_cycles:]
                f.loc[ix, c] = f.loc[ix, c] + sign * step_fraction * rng[c]
                frames.append(f)
                meta.append((c, sign))
        res = self._predict_raw_windows(frames)
        base = res[0]["rul"]
        table = {}
        for (c, sign), r in zip(meta, res[1:]):
            table.setdefault(c, {"sensor_type": c, "offset": round(float(step_fraction * rng[c]), 4)})
            table[c]["rul_minus" if sign < 0 else "rul_plus"] = round(r["rul"] - base, 2)
        rows = list(table.values())
        for r in rows:
            r["impact"] = max(abs(r["rul_minus"]), abs(r["rul_plus"]))
        return sorted(rows, key=lambda r: r["impact"], reverse=True)

    # GET /alerts
    def list_alerts(self, machine_id: int | None = None, severity: str | None = None,
                    status: str | None = None, page: int = 1, page_size: int = 100, **_f) -> dict:
        items = []
        for a in sorted(self._alerts.values(), key=lambda a: a["created_at"], reverse=True):
            v = self._alert_view(a)
            if machine_id is not None and v["machine_id"] != int(machine_id):
                continue
            if severity and v["severity"] != severity:
                continue
            if status and v["status"] != status:
                continue
            items.append(v)
        return self._page(items, page, page_size)

    def get_alert(self, alert_id: int) -> dict:
        a = self._get_alert(alert_id)
        return {"alert": self._alert_view(a), "prediction": self.get_prediction(a["prediction_id"]),
                "status_history": self._alert_history_rows(int(alert_id))}

    def acknowledge_alert(self, alert_id: int) -> dict:
        with self._lock:
            v = self._alert_view(self._get_alert(alert_id))
            if v["status"] != "new":
                raise ApiError(409, "ALREADY_ACKNOWLEDGED", f"alert {alert_id} is {v['status']}")
            self._add_status(int(alert_id), "acknowledged")
            v = self._alert_view(self._get_alert(alert_id))
            return {k: v[k] for k in ("alert_id", "status", "acknowledged_by", "acknowledged_at")}

    def escalate_alert(self, alert_id: int, note: str | None = None) -> dict:
        with self._lock:
            v = self._alert_view(self._get_alert(alert_id))
            if v["status"] not in ("new", "acknowledged"):
                raise ApiError(409, "INVALID_TRANSITION", f"alert {alert_id} is {v['status']}")
            self._add_status(int(alert_id), "escalated", note)
            return {"alert_id": int(alert_id), "status": "escalated"}

    def alert_history(self, alert_id: int) -> dict:
        self._get_alert(alert_id)
        return {"items": self._alert_history_rows(int(alert_id))}

    # POST /maintenance-actions
    def create_maintenance_action(self, alert_id: int, action_type: str, description: str = "") -> dict:
        if action_type not in ("inspection", "repair", "replacement", "false_alarm"):
            raise ApiError(422, "VALIDATION_ERROR", "invalid action_type")
        with self._lock:
            a = self._get_alert(alert_id)
            if self._alert_view(a)["status"] == "closed":
                raise ApiError(409, "ALERT_ALREADY_CLOSED", f"alert {alert_id} is closed")
            action = {"action_id": len(self._state["maintenance_actions"]) + 1, "alert_id": int(alert_id),
                      "machine_id": a["machine_id"], "technician_id": LOCAL_USER["username"],
                      "action_type": action_type, "description": description,
                      "performed_at": _iso(datetime.now(timezone.utc))}
            self._state["maintenance_actions"].append(action)
            self._add_status(int(alert_id), "closed", f"{action_type}: {description}".strip(": "))
            return action

    def list_maintenance_actions(self, machine_id: int | None = None, **_f) -> dict:
        items = [m for m in self._state["maintenance_actions"]
                 if machine_id is None or m["machine_id"] == int(machine_id)]
        return self._page(items, 1, 100)

    # GET/PUT /thresholds
    def list_thresholds(self, machine_id: int | None = None) -> dict:
        return {"items": copy.deepcopy(self._state["thresholds"])}

    def update_threshold(self, threshold_id: int, warning_value: float, critical_value: float,
                         reason: str = "") -> dict:
        with self._lock:
            t = next((t for t in self._state["thresholds"] if t["threshold_id"] == int(threshold_id)), None)
            if t is None:
                raise ApiError(404, "THRESHOLD_NOT_FOUND", f"threshold {threshold_id} does not exist")
            w, c = float(warning_value), float(critical_value)
            try:
                validate_threshold(t["metric"], w, c)
            except ValueError as exc:
                raise ApiError(422, "VALIDATION_ERROR", str(exc))
            now = _iso(datetime.now(timezone.utc))
            self._state["threshold_changes"].append({
                "change_id": len(self._state["threshold_changes"]) + 1, "threshold_id": t["threshold_id"],
                "old_warning_value": t["warning_value"], "old_critical_value": t["critical_value"],
                "new_warning_value": w, "new_critical_value": c,
                "changed_by": LOCAL_USER["username"], "reason": reason, "changed_at": now})
            t.update(warning_value=w, critical_value=c, updated_by=LOCAL_USER["username"], updated_at=now)
            self._save_state()
            self._rebuild_alerts()
            return copy.deepcopy(t)

    def list_threshold_changes(self) -> dict:
        return {"items": list(reversed(self._state["threshold_changes"]))}

    # POST /chat/sessions and /chat/sessions/{id}/ask - the same assistant module the API uses (src/assistant.py)
    def create_chat_session(self, machine_id: int | None = None) -> dict:
        self._chat_counter = getattr(self, "_chat_counter", 0) + 1
        return {"session_id": self._chat_counter, "machine_id": machine_id}

    def ask_assistant(self, session_id: int, question: str, machine_id: int | None = None) -> dict:
        from assistant import Assistant, build_context
        context = build_context({"machine_id": machine_id, "name": None}, None)
        if machine_id is not None:
            detail = self.get_machine(machine_id)
            latest = detail["latest_prediction"]
            drivers = []
            if latest["severity"] != "normal":
                try:  # top-3 SHAP drivers make the answer more useful; skipped if SHAP is unavailable
                    drivers = self.get_explanation(latest["prediction_id"], "shap", 3)["contributions"]
                except Exception:  # noqa: BLE001
                    drivers = []
            open_alerts = self.list_alerts(machine_id=machine_id, page_size=100)["items"]
            context = build_context(detail["machine"], latest, sum(a["status"] != "closed" for a in open_alerts), drivers)
        return Assistant().ask(question, context)

    # GET /reports/machines/{id}
    def get_report(self, machine_id: int, roi: dict | None = None, date_from=None, date_to=None) -> bytes:
        from reports.pdf import collect_report_data, build_pdf
        self._check_machine(machine_id)
        data = collect_report_data(self, machine_id, roi=roi, date_from=date_from, date_to=date_to)
        return build_pdf(data)
