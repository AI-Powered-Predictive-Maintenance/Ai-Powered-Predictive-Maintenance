"""Task 6 (QA, Database & Integration): the Stage 4 endpoints that were missing from the backend.

Users and roles, alerts with their life cycle, thresholds with an audit trail, maintenance
actions, machine / prediction detail, what-if simulation and SHAP / LIME explanations.
The business rules live in src/alert_logic.py (pure Python, unit tested); this module only
connects them to HTTP and to the database.
"""
from __future__ import annotations

import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import Body, Depends, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, or_, select
from sqlalchemy.exc import IntegrityError

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import alert_logic as logic  # noqa: E402
from assistant import Assistant, build_context  # noqa: E402

from .auth import require_role  # noqa: E402
from .db import (Alert, AlertStatusHistory, ChatMessage, ChatSession, MaintenanceAction, Machine, ModelRegistry, Prediction, SensorLog,  # noqa: E402
                 Threshold, ThresholdChange, User, as_utc, latest_timestamps)
from .deps import get_model_service, get_session, get_settings_dep  # noqa: E402
from .errors import ApiError  # noqa: E402
from .model_service import ALLOWED_CHANNELS, ContractError, required_channels, required_rows  # noqa: E402
from .security import hash_password  # noqa: E402

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
Role = Literal["admin", "engineer", "operator"]


# ----------------------------------------------------------------------------- helpers
def iso(value):
    return as_utc(value).isoformat() if value is not None else None


def paged(items, total, page, page_size):
    return {"items": items, "total": total, "page": page, "page_size": page_size}


def page_params(page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=1000)):
    return page, page_size


def prediction_dict(p: Prediction) -> dict:
    """Stage 4 field names plus the original Task 4 names (rul_mean, rul_lower, ...)."""
    return {
        "prediction_id": p.id, "machine_id": p.machine_id, "model": p.model_name, "model_name": p.model_name,
        "predicted_at": iso(p.created_at), "created_at": iso(p.created_at),
        "rul": p.rul_mean, "rul_low": p.rul_lower, "rul_high": p.rul_upper,
        "rul_mean": p.rul_mean, "rul_lower": p.rul_lower, "rul_upper": p.rul_upper, "rul_std": p.rul_std,
        "failure_probability": p.failure_probability, "anomaly_score": p.anomaly_score,
        "severity": p.severity, "explanation_ref": p.explanation_ref,
        "window_size": p.window_size, "latency_ms": p.latency_ms,
    }


def alert_dict(a: Alert) -> dict:
    return {"alert_id": a.id, "machine_id": a.machine_id, "prediction_id": a.prediction_id, "severity": a.severity,
            "status": a.status, "message": a.message, "created_at": iso(a.created_at),
            "acknowledged_by": a.acknowledged_by, "acknowledged_at": iso(a.acknowledged_at)}


def history_dict(h: AlertStatusHistory) -> dict:
    return {"history_id": h.id, "alert_id": h.alert_id, "status": h.status, "changed_by": h.changed_by,
            "note": h.note, "changed_at": iso(h.changed_at)}


def threshold_dict(t: Threshold) -> dict:
    return {"threshold_id": t.id, "machine_id": t.machine_id, "sensor_type": t.sensor_type, "metric": t.metric,
            "warning_value": t.warning_value, "critical_value": t.critical_value, "updated_by": t.updated_by,
            "updated_at": iso(t.updated_at)}


def thresholds_for(session, machine_id):
    """Global limits, overridden per metric by machine-specific limits when they exist."""
    rows = session.execute(select(Threshold).where(or_(Threshold.machine_id.is_(None), Threshold.machine_id == machine_id))).scalars().all()
    by_metric = {}
    for row in sorted(rows, key=lambda r: r.machine_id is not None):  # machine rows come last and win
        by_metric[row.metric] = {"metric": row.metric, "warning_value": row.warning_value, "critical_value": row.critical_value}
    return list(by_metric.values()) or [dict(t) for t in logic.DEFAULT_THRESHOLDS]


def require_machine(session, machine_id) -> Machine:
    machine = session.get(Machine, machine_id)
    if machine is None:
        raise ApiError("MACHINE_NOT_FOUND", f"machine {machine_id} not found", 404)
    return machine


def window_frame(session, service, machine_id, window_size, end=None):
    """Last `window_size` complete cycles of a machine as a wide frame (index = timestamp)."""
    timestamps = latest_timestamps(session, machine_id, window_size if end is None else 100000)
    if end is not None:
        timestamps = [t for t in timestamps if t <= as_utc(end)][:window_size]
    if not timestamps:
        raise ContractError("INSUFFICIENT_DATA", "machine has no sensor logs yet", 422)
    oldest = min(timestamps)
    stmt = select(SensorLog).where(SensorLog.machine_id == machine_id, SensorLog.timestamp >= oldest)
    wanted = set(timestamps)
    rows = [(as_utc(r.timestamp), r.sensor_type, r.value) for r in session.execute(stmt).scalars() if as_utc(r.timestamp) in wanted]
    frame = pd.DataFrame(rows, columns=["timestamp", "sensor_type", "value"])
    wide = frame.pivot(index="timestamp", columns="sensor_type", values="value").sort_index()
    need = required_channels(service.artifacts)
    missing = sorted(set(need) - set(wide.columns))
    if missing or wide[need].isna().any().any():
        raise ContractError("VALIDATION_ERROR", f"stored window has incomplete cycles (missing {missing or 'values'})", 422)
    return wide[[c for c in ALLOWED_CHANNELS if c in wide.columns]]


def machine_item(session, machine: Machine) -> dict:
    """Fleet row: status, latest prediction and number of open alerts (FR-UI-01)."""
    last = session.execute(select(Prediction).where(Prediction.machine_id == machine.id)
                           .order_by(Prediction.id.desc()).limit(1)).scalars().first()
    open_alerts = session.execute(select(func.count(Alert.id)).where(Alert.machine_id == machine.id, Alert.status != "closed")).scalar_one()
    return {"machine_id": machine.id, "name": machine.name, "status": machine.status, "installed_at": iso(machine.created_at),
            "latest_rul": last.rul_mean if last else None, "latest_rul_low": last.rul_lower if last else None,
            "latest_rul_high": last.rul_upper if last else None,
            "latest_failure_probability": last.failure_probability if last else None,
            "latest_severity": last.severity if last else None, "open_alerts": int(open_alerts)}


# --------------------------------------------------------------- prediction -> severity -> alert
def assess(session, machine_id, rul_mean, rul_std, anomaly_score=None):
    """Probability + severity of a new prediction using the thresholds of that machine."""
    probability = logic.failure_probability(rul_mean, rul_std)
    values = {"rul": rul_mean, "failure_probability": probability, "anomaly_score": anomaly_score}
    severity = logic.classify(values, thresholds_for(session, machine_id))
    previous = session.execute(select(Prediction.severity).where(Prediction.machine_id == machine_id)
                               .order_by(Prediction.id.desc()).limit(1)).scalar()
    return {"failure_probability": probability, "severity": severity, "previous_severity": previous or "normal"}


def raise_alert_if_needed(session, machine: Machine, record: Prediction, previous_severity: str):
    """Creates the ALERTS row and its first ALERT_STATUS_HISTORY row in the caller's transaction."""
    if not logic.next_alert_needed(previous_severity, record.severity):
        return None
    record.explanation_ref = (f"shap/xgboost/{record.id}" if record.model_name == "xgboost"
                              else f"ig/{record.model_name}/{record.id}")
    message = logic.alert_message(machine.name or machine.id, record.rul_mean, record.rul_lower, record.rul_upper,
                                  record.failure_probability or 0.0, record.severity)
    alert = Alert(machine_id=machine.id, prediction_id=record.id, severity=record.severity, status="new", message=message)
    session.add(alert)
    session.flush()
    session.add(AlertStatusHistory(alert_id=alert.id, status="new", changed_by=None))
    return alert


# ----------------------------------------------------------------------------- request bodies
class UserCreate(BaseModel):
    username: str = Field(min_length=3, max_length=50, pattern=r"^[A-Za-z0-9._-]+$")
    email: str = Field(max_length=255)
    password: str = Field(min_length=8, max_length=128)
    role: Role


class UserUpdate(BaseModel):
    role: Role | None = None
    password: str | None = Field(default=None, min_length=8, max_length=128)


class MachineUpdate(BaseModel):
    name: str | None = Field(default=None, max_length=128)
    status: Literal["running", "idle", "maintenance", "offline"] | None = None


class EscalateBody(BaseModel):
    note: str | None = Field(default=None, max_length=1000)


class MaintenanceBody(BaseModel):
    alert_id: int
    action_type: Literal["inspection", "repair", "replacement", "false_alarm"]
    description: str = Field(default="", max_length=2000)


class ChatSessionBody(BaseModel):
    machine_id: str | None = None


class AskBody(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


class ThresholdBody(BaseModel):
    warning_value: float
    critical_value: float
    reason: str = Field(default="", max_length=1000)


# ----------------------------------------------------------------------------- routes
def register(app, prefix: str):
    def user_dict(u: User) -> dict:
        return {"user_id": u.id, "username": u.username, "email": u.email, "role": u.role, "created_at": iso(u.created_at)}

    # ---- auth / users (NFR-SEC-01) ------------------------------------------------------
    @app.get(f"{prefix}/auth/me", tags=["auth"])
    def me(claims=Depends(require_role("operator"))):
        return {"username": claims["sub"], "role": claims["role"]}

    @app.get(f"{prefix}/users", tags=["users"])
    def list_users(role: str | None = None, pg=Depends(page_params), session=Depends(get_session), _=Depends(require_role("admin"))):
        page, size = pg
        stmt = select(User).order_by(User.id)
        if role:
            stmt = stmt.where(User.role == role)
        rows = session.execute(stmt).scalars().all()
        return paged([user_dict(u) for u in rows[(page - 1) * size: page * size]], len(rows), page, size)

    @app.post(f"{prefix}/users", status_code=201, tags=["users"])
    def create_user(body: UserCreate, session=Depends(get_session), _=Depends(require_role("admin"))):
        if not EMAIL_RE.match(body.email):
            raise ApiError("VALIDATION_ERROR", "email: not a valid e-mail address", 422)
        user = User(username=body.username, email=body.email, password_hash=hash_password(body.password), role=body.role)
        session.add(user)
        try:
            session.commit()
        except IntegrityError:
            session.rollback()
            raise ApiError("USERNAME_EXISTS", "username or e-mail already used", 409)
        return user_dict(user)

    @app.put(prefix + "/users/{user_id}", tags=["users"])
    def update_user(user_id: int, body: UserUpdate, session=Depends(get_session), _=Depends(require_role("admin"))):
        user = session.get(User, user_id)
        if user is None:
            raise ApiError("USER_NOT_FOUND", f"user {user_id} not found", 404)
        if body.role:
            user.role = body.role
        if body.password:
            user.password_hash = hash_password(body.password)
        session.commit()
        return user_dict(user)

    @app.delete(prefix + "/users/{user_id}", status_code=204, tags=["users"])
    def delete_user(user_id: int, session=Depends(get_session), _=Depends(require_role("admin"))):
        user = session.get(User, user_id)
        if user is None:
            raise ApiError("USER_NOT_FOUND", f"user {user_id} not found", 404)
        session.delete(user)
        session.commit()

    # ---- machines / predictions detail ---------------------------------------------------
    @app.get(prefix + "/machines/{machine_id}", tags=["machines"])
    def machine_detail(machine_id: str, session=Depends(get_session), _=Depends(require_role("operator"))):
        machine = require_machine(session, machine_id)
        last = session.execute(select(Prediction).where(Prediction.machine_id == machine_id).order_by(Prediction.id.desc()).limit(1)).scalars().first()
        readings = {}
        stamps = latest_timestamps(session, machine_id, 1)
        if stamps:
            rows = session.execute(select(SensorLog).where(SensorLog.machine_id == machine_id, SensorLog.timestamp == stamps[0])).scalars()
            readings = {r.sensor_type: r.value for r in rows}
        item = machine_item(session, machine)
        return {"machine": {k: item[k] for k in ("machine_id", "name", "status", "installed_at")},
                "latest_prediction": prediction_dict(last) if last else None, "latest_readings": readings}

    @app.put(prefix + "/machines/{machine_id}", tags=["machines"])
    def update_machine(machine_id: str, body: MachineUpdate, session=Depends(get_session), _=Depends(require_role("admin"))):
        machine = require_machine(session, machine_id)
        if body.name is not None:
            machine.name = body.name
        if body.status is not None:
            machine.status = body.status
        session.commit()
        return {k: machine_item(session, machine)[k] for k in ("machine_id", "name", "status", "installed_at")}

    @app.delete(prefix + "/machines/{machine_id}", status_code=204, tags=["machines"])
    def delete_machine(machine_id: str, session=Depends(get_session), _=Depends(require_role("admin"))):
        machine = require_machine(session, machine_id)
        has_data = session.execute(select(func.count(SensorLog.id)).where(SensorLog.machine_id == machine_id)).scalar_one() \
            or session.execute(select(func.count(Prediction.id)).where(Prediction.machine_id == machine_id)).scalar_one()
        if has_data:
            raise ApiError("MACHINE_HAS_DEPENDENCIES", "machine has sensor logs or predictions", 409)
        session.delete(machine)
        session.commit()

    @app.get(prefix + "/predictions/{prediction_id}", tags=["predictions"])
    def prediction_detail(prediction_id: int, session=Depends(get_session), _=Depends(require_role("operator"))):
        record = session.get(Prediction, prediction_id)
        if record is None:
            raise ApiError("PREDICTION_NOT_FOUND", f"prediction {prediction_id} not found", 404)
        alert_id = session.execute(select(Alert.id).where(Alert.prediction_id == prediction_id)).scalar()
        return dict(prediction_dict(record), alert_id=alert_id)

    # ---- explanations (FR-UI-02) ---------------------------------------------------------
    @app.get(prefix + "/predictions/{prediction_id}/explanation", tags=["xai"])
    def explanation(request: Request, prediction_id: int, method: Literal["ig", "shap", "lime"] | None = None,
                    top_k: int = Query(3, ge=1, le=200),
                    session=Depends(get_session), service=Depends(get_model_service), _=Depends(require_role("engineer"))):
        """Default method: Integrated Gradients on the model that made the prediction (GRU), so the
        explanation is about the RUL the user sees. SHAP / LIME explain the XGBoost baseline and
        say so in `explained_model`."""
        record = session.get(Prediction, prediction_id)
        if record is None:
            raise ApiError("PREDICTION_NOT_FOUND", f"prediction {prediction_id} not found", 404)
        from .xai_service import build_sequence, build_vector, get_explainer, get_ig_explainer  # lazy: needs xgboost + shap
        sequence_model = record.model_name != "xgboost"
        method = method or ("ig" if sequence_model else "shap")
        window = record.window_size or 30
        frame = window_frame(session, service, record.machine_id, window, end=record.created_at)
        if method == "ig":
            name = record.model_name if sequence_model else service.default_model
            out = get_ig_explainer(request.app, service, name).explain(
                build_sequence(frame, service, full_history=len(frame) < window), top_k=top_k)
        else:
            out = get_explainer(request.app, service).explain(build_vector(frame, service), method=method, top_k=top_k)
        return dict(out, prediction_id=prediction_id, prediction_model=record.model_name)

    # ---- what-if simulation (FR-UI-04): nothing is stored ----------------------------------
    @app.post(prefix + "/machines/{machine_id}/simulations", tags=["simulation"])
    def simulate(machine_id: str, body: dict = Body(...), session=Depends(get_session), service=Depends(get_model_service),
                 _=Depends(require_role("engineer"))):
        require_machine(session, machine_id)
        adjustments = body.get("adjustments") or []
        allowed = set(ALLOWED_CHANNELS)
        for adj in adjustments:
            if adj.get("sensor_type") not in allowed:
                raise ApiError("VALIDATION_ERROR", f"unknown sensor_type {adj.get('sensor_type')!r}", 422)
            if adj.get("mode") not in ("set", "offset", "scale"):
                raise ApiError("VALIDATION_ERROR", "mode must be set, offset or scale", 422)
        frame = window_frame(session, service, machine_id, required_rows(service.default_model))
        simulated = frame.copy()
        tail = simulated.index[-30:]
        for adj in adjustments:
            column, mode, value = adj["sensor_type"], adj["mode"], float(adj["value"])
            if mode == "set":
                simulated.loc[tail, column] = value
            elif mode == "offset":
                simulated.loc[tail, column] = simulated.loc[tail, column] + value
            else:
                simulated.loc[tail, column] = simulated.loc[tail, column] * value
        thresholds = thresholds_for(session, machine_id)

        full = len(frame) < required_rows(service.default_model)

        def view(window):
            res = service.predict(window, full_history=full)
            prob = logic.failure_probability(res["rul_mean"], res["rul_std"])
            anom = res.get("anomaly_score")
            sev = logic.classify({"rul": res["rul_mean"], "failure_probability": prob, "anomaly_score": anom}, thresholds)
            return {"rul": round(res["rul_mean"], 2), "rul_low": round(res["rul_lower"], 2), "rul_high": round(res["rul_upper"], 2),
                    "failure_probability": round(prob, 4),
                    "anomaly_score": round(anom, 4) if anom is not None else None,
                    "severity": sev}

        base, sim = view(frame), view(simulated)
        anom_delta = (
            round(sim["anomaly_score"] - base["anomaly_score"], 4)
            if base["anomaly_score"] is not None and sim["anomaly_score"] is not None
            else None
        )
        out = {"machine_id": machine_id, "baseline": base, "simulated": sim, "stored": False,
               "delta": {"rul": round(sim["rul"] - base["rul"], 2), "failure_probability": round(sim["failure_probability"] - base["failure_probability"], 4),
                         "anomaly_score": anom_delta}}
        roi = body.get("roi")
        if roi:
            from reports.roi import roi_breakdown
            out["roi"] = roi_breakdown(**roi)
            out["roi_savings"] = out["roi"]["net_savings"]
        return out

    # ---- alerts (FR-AI-05) ---------------------------------------------------------------
    def get_alert(session, alert_id) -> Alert:
        alert = session.get(Alert, alert_id)
        if alert is None:
            raise ApiError("ALERT_NOT_FOUND", f"alert {alert_id} not found", 404)
        return alert

    def set_status(session, alert: Alert, status: str, user: str, note=None):
        if not logic.can_transition(alert.status, status):
            code = "ALREADY_ACKNOWLEDGED" if status == "acknowledged" and alert.status != "new" else "INVALID_TRANSITION"
            raise ApiError(code, f"alert {alert.id} is {alert.status}; cannot become {status}", 409)
        alert.status = status
        if status == "acknowledged":
            alert.acknowledged_by, alert.acknowledged_at = user, datetime.now(timezone.utc)
        session.add(AlertStatusHistory(alert_id=alert.id, status=status, changed_by=user, note=note))

    @app.get(f"{prefix}/alerts", tags=["alerts"])
    def list_alerts(machine_id: str | None = None, severity: Literal["warning", "critical"] | None = None,
                    status: Literal["new", "acknowledged", "escalated", "closed"] | None = None,
                    pg=Depends(page_params), session=Depends(get_session), _=Depends(require_role("operator"))):
        page, size = pg
        stmt = select(Alert).order_by(Alert.created_at.desc(), Alert.id.desc())
        for column, value in ((Alert.machine_id, machine_id), (Alert.severity, severity), (Alert.status, status)):
            if value:
                stmt = stmt.where(column == value)
        rows = session.execute(stmt).scalars().all()
        return paged([alert_dict(a) for a in rows[(page - 1) * size: page * size]], len(rows), page, size)

    @app.get(prefix + "/alerts/{alert_id}", tags=["alerts"])
    def alert_detail(alert_id: int, session=Depends(get_session), _=Depends(require_role("operator"))):
        alert = get_alert(session, alert_id)
        history = session.execute(select(AlertStatusHistory).where(AlertStatusHistory.alert_id == alert_id).order_by(AlertStatusHistory.id)).scalars()
        prediction = session.get(Prediction, alert.prediction_id)
        return {"alert": alert_dict(alert), "prediction": prediction_dict(prediction) if prediction else None,
                "status_history": [history_dict(h) for h in history]}

    @app.put(prefix + "/alerts/{alert_id}/acknowledge", tags=["alerts"])
    def acknowledge(alert_id: int, session=Depends(get_session), claims=Depends(require_role("operator"))):
        alert = get_alert(session, alert_id)
        set_status(session, alert, "acknowledged", claims["sub"])
        session.commit()
        return {"alert_id": alert.id, "status": alert.status, "acknowledged_by": alert.acknowledged_by,
                "acknowledged_at": iso(alert.acknowledged_at)}

    @app.put(prefix + "/alerts/{alert_id}/escalate", tags=["alerts"])
    def escalate(alert_id: int, body: EscalateBody | None = None, session=Depends(get_session), claims=Depends(require_role("operator"))):
        alert = get_alert(session, alert_id)
        set_status(session, alert, "escalated", claims["sub"], body.note if body else None)
        session.commit()
        return {"alert_id": alert.id, "status": alert.status}

    @app.get(prefix + "/alerts/{alert_id}/history", tags=["alerts"])
    def alert_history(alert_id: int, session=Depends(get_session), _=Depends(require_role("operator"))):
        get_alert(session, alert_id)
        rows = session.execute(select(AlertStatusHistory).where(AlertStatusHistory.alert_id == alert_id).order_by(AlertStatusHistory.id)).scalars()
        return {"items": [history_dict(h) for h in rows]}

    # ---- maintenance actions (UC-09): logging a repair closes the alert ----------------------
    @app.post(f"{prefix}/maintenance-actions", status_code=201, tags=["maintenance"])
    def log_action(body: MaintenanceBody, session=Depends(get_session), claims=Depends(require_role("engineer"))):
        alert = get_alert(session, body.alert_id)
        if alert.status == "closed":
            raise ApiError("ALERT_ALREADY_CLOSED", f"alert {alert.id} is already closed", 409)
        if alert.status == "new":  # a technician who repairs a new alert acknowledges it first (audit trail stays complete)
            set_status(session, alert, "acknowledged", claims["sub"], "acknowledged while logging a maintenance action")
        action = MaintenanceAction(alert_id=alert.id, machine_id=alert.machine_id, technician=claims["sub"],
                                   action_type=body.action_type, description=body.description)
        session.add(action)
        set_status(session, alert, "closed", claims["sub"], f"{body.action_type}: {body.description}".strip(": "))
        session.commit()
        return {"action_id": action.id, "alert_id": alert.id, "machine_id": alert.machine_id, "technician_id": claims["sub"],
                "action_type": action.action_type, "description": action.description, "performed_at": iso(action.performed_at)}

    @app.get(f"{prefix}/maintenance-actions", tags=["maintenance"])
    def list_actions(machine_id: str | None = None, pg=Depends(page_params), session=Depends(get_session), _=Depends(require_role("operator"))):
        page, size = pg
        stmt = select(MaintenanceAction).order_by(MaintenanceAction.id.desc())
        if machine_id:
            stmt = stmt.where(MaintenanceAction.machine_id == machine_id)
        rows = session.execute(stmt).scalars().all()
        items = [{"action_id": a.id, "alert_id": a.alert_id, "machine_id": a.machine_id, "technician_id": a.technician,
                  "action_type": a.action_type, "description": a.description, "performed_at": iso(a.performed_at)}
                 for a in rows[(page - 1) * size: page * size]]
        return paged(items, len(rows), page, size)

    # ---- thresholds (FR-UI-03) -----------------------------------------------------------
    @app.get(f"{prefix}/thresholds", tags=["thresholds"])
    def list_thresholds(machine_id: str | None = None, session=Depends(get_session), _=Depends(require_role("operator"))):
        stmt = select(Threshold).order_by(Threshold.id)
        if machine_id:
            stmt = stmt.where(or_(Threshold.machine_id.is_(None), Threshold.machine_id == machine_id))
        return {"items": [threshold_dict(t) for t in session.execute(stmt).scalars()]}

    @app.put(prefix + "/thresholds/{threshold_id}", tags=["thresholds"])
    def update_threshold(threshold_id: int, body: ThresholdBody, session=Depends(get_session), claims=Depends(require_role("engineer"))):
        threshold = session.get(Threshold, threshold_id)
        if threshold is None:
            raise ApiError("THRESHOLD_NOT_FOUND", f"threshold {threshold_id} not found", 404)
        try:
            logic.validate_threshold(threshold.metric, body.warning_value, body.critical_value)
        except ValueError as exc:
            raise ApiError("VALIDATION_ERROR", str(exc), 422)
        session.add(ThresholdChange(threshold_id=threshold.id, changed_by=claims["sub"], old_warning=threshold.warning_value,
                                    new_warning=body.warning_value, old_critical=threshold.critical_value,
                                    new_critical=body.critical_value, reason=body.reason))
        threshold.warning_value, threshold.critical_value = body.warning_value, body.critical_value
        threshold.updated_by, threshold.updated_at = claims["sub"], datetime.now(timezone.utc)
        session.commit()
        return threshold_dict(threshold)

    @app.get(f"{prefix}/threshold-changes", tags=["thresholds"])
    def threshold_changes(pg=Depends(page_params), session=Depends(get_session), _=Depends(require_role("engineer"))):
        page, size = pg
        rows = session.execute(select(ThresholdChange).order_by(ThresholdChange.id.desc())).scalars().all()
        items = [{"change_id": c.id, "threshold_id": c.threshold_id, "changed_by": c.changed_by, "old_warning_value": c.old_warning,
                  "new_warning_value": c.new_warning, "old_critical_value": c.old_critical, "new_critical_value": c.new_critical,
                  "reason": c.reason, "changed_at": iso(c.changed_at)} for c in rows[(page - 1) * size: page * size]]
        return paged(items, len(rows), page, size)

    # ---- model registry (FR-AI-07) -----------------------------------------------------------
    @app.get(f"{prefix}/models/registry", tags=["models"])
    def model_registry(session=Depends(get_session), _=Depends(require_role("operator"))):
        rows = session.execute(select(ModelRegistry).order_by(ModelRegistry.id)).scalars()
        return {"items": [{"model_id": m.id, "model_name": m.model_name, "version": m.version, "is_active": m.is_active} for m in rows]}

    @app.put(prefix + "/models/{model_id}/activate", tags=["models"])
    def activate_model(request: Request, model_id: int, session=Depends(get_session), service=Depends(get_model_service),
                       _=Depends(require_role("admin"))):
        row = session.get(ModelRegistry, model_id)
        if row is None:
            raise ApiError("MODEL_NOT_FOUND", f"model {model_id} not found", 404)
        for other in session.execute(select(ModelRegistry)).scalars():
            other.is_active = other.id == model_id   # previous model is deactivated in the same transaction
        service.default_model = row.model_name
        session.commit()
        return {"model_id": row.id, "model_name": row.model_name, "version": row.version, "is_active": True}

    # ---- maintenance assistant (FR-LLM-01 / FR-LLM-02): runs in the backend so keys stay server-side ----
    assistant = Assistant()

    def own_session(session, session_id, claims) -> ChatSession:
        chat = session.get(ChatSession, session_id)
        if chat is None:
            raise ApiError("SESSION_NOT_FOUND", f"chat session {session_id} not found", 404)
        if chat.username != claims["sub"] and claims["role"] != "admin":
            raise ApiError("FORBIDDEN", "this chat session belongs to another user", 403)
        return chat

    @app.post(f"{prefix}/chat/sessions", status_code=201, tags=["assistant"])
    def create_chat(body: ChatSessionBody, session=Depends(get_session), claims=Depends(require_role("operator"))):
        if body.machine_id:
            require_machine(session, body.machine_id)
        chat = ChatSession(username=claims["sub"], machine_id=body.machine_id)
        session.add(chat)
        session.commit()
        return {"session_id": chat.id, "user_id": chat.username, "machine_id": chat.machine_id, "started_at": iso(chat.started_at)}

    @app.get(f"{prefix}/chat/sessions", tags=["assistant"])
    def list_chats(machine_id: str | None = None, pg=Depends(page_params), session=Depends(get_session), claims=Depends(require_role("operator"))):
        page, size = pg
        stmt = select(ChatSession).where(ChatSession.username == claims["sub"]).order_by(ChatSession.id.desc())
        if machine_id:
            stmt = stmt.where(ChatSession.machine_id == machine_id)
        rows = session.execute(stmt).scalars().all()
        items = [{"session_id": c.id, "machine_id": c.machine_id, "started_at": iso(c.started_at)} for c in rows[(page - 1) * size: page * size]]
        return paged(items, len(rows), page, size)

    @app.get(prefix + "/chat/sessions/{session_id}/messages", tags=["assistant"])
    def chat_messages(session_id: int, session=Depends(get_session), claims=Depends(require_role("operator"))):
        own_session(session, session_id, claims)
        rows = session.execute(select(ChatMessage).where(ChatMessage.session_id == session_id).order_by(ChatMessage.id)).scalars()
        return {"items": [{"message_id": m.id, "sender": m.sender, "content": m.content, "sent_at": iso(m.sent_at)} for m in rows]}

    @app.post(prefix + "/chat/sessions/{session_id}/ask", status_code=201, tags=["assistant"])
    def ask(session_id: int, body: AskBody, session=Depends(get_session), claims=Depends(require_role("operator"))):
        chat = own_session(session, session_id, claims)
        user_msg = ChatMessage(session_id=chat.id, sender="user", content=body.question)
        session.add(user_msg)
        context = build_context({"machine_id": chat.machine_id, "name": None}, None)
        if chat.machine_id:
            machine = session.get(Machine, chat.machine_id)
            item = machine_item(session, machine)
            last = session.execute(select(Prediction).where(Prediction.machine_id == chat.machine_id).order_by(Prediction.id.desc()).limit(1)).scalars().first()
            context = build_context({"machine_id": machine.id, "name": machine.name}, prediction_dict(last) if last else None, item["open_alerts"])
        result = assistant.ask(body.question, context)
        reply = ChatMessage(session_id=chat.id, sender="assistant", content=result["answer"])
        session.add(reply)
        session.commit()
        return {"user_message": {"message_id": user_msg.id, "content": user_msg.content},
                "assistant_message": {"message_id": reply.id, "content": reply.content},
                "model_used": result["model_used"], "refused": result["refused"]}

    @app.delete(prefix + "/chat/sessions/{session_id}", status_code=204, tags=["assistant"])
    def delete_chat(session_id: int, session=Depends(get_session), claims=Depends(require_role("operator"))):
        chat = own_session(session, session_id, claims)
        for message in session.execute(select(ChatMessage).where(ChatMessage.session_id == chat.id)).scalars():
            session.delete(message)
        session.delete(chat)
        session.commit()