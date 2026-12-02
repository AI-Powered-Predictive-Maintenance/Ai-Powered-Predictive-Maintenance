"""API integration layer for the Streamlit UI.

`get_client()` returns either:

* `RemoteClient` - talks to the HexaMind FastAPI backend over HTTP/REST (Stage 4, section 6):
  base URL `HEXAMIND_API_URL` (e.g. http://localhost:8000/api/v1), JWT bearer token from
  `HEXAMIND_API_TOKEN` or from POST /auth/login with `HEXAMIND_API_USER` / `HEXAMIND_API_PASSWORD`.
* `LocalBackend` - same methods and JSON shapes, computed in-process from the real models and the
  FD001 test engines. Used automatically when the API is not configured or not reachable.

Pages only call the methods below, so switching backends needs no UI change.
"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path

import pandas as pd

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

from ui.local_backend import ApiError, LocalBackend, ROOT

DEFAULT_TIMEOUT = 15
ALL_FEATURES = 62  # top_k that returns every model feature

# Stage 4 roles: operator (read, acknowledge, escalate, assistant); engineer adds ingestion,
# predictions, explanations, simulations, thresholds, reports; admin adds users, machines, models.
ROLE_PERMISSIONS = {
    "operator": {"read", "acknowledge", "escalate"},
    "engineer": {"read", "acknowledge", "escalate", "predictions", "explanations", "simulations",
                 "thresholds", "reports", "maintenance"},
    "admin": {"read", "acknowledge", "escalate", "predictions", "explanations", "simulations",
              "thresholds", "reports", "maintenance", "users", "machines", "models"},
}


def can(role: str | None, permission: str) -> bool:
    return permission in ROLE_PERMISSIONS.get(role or "", set())


class RemoteClient:
    mode = "remote"

    def __init__(self, base_url: str, token: str | None = None, timeout: int = DEFAULT_TIMEOUT):
        if requests is None:
            raise RuntimeError("the requests package is required for the remote API")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.session = requests.Session()
        self.token = None
        if token:
            self.set_token(token)

    # ------------------------------------------------------------------ plumbing
    def set_token(self, token: str):
        self.token = token
        self.session.headers["Authorization"] = f"Bearer {token}"

    def _request(self, method: str, path: str, *, params=None, json_body=None, raw=False):
        params = {k: v for k, v in (params or {}).items() if v is not None}
        try:
            resp = self.session.request(method, f"{self.base_url}{path}", params=params,
                                        json=json_body, timeout=self.timeout)
        except requests.RequestException as exc:
            raise ApiError(503, "API_UNREACHABLE", str(exc)) from exc
        if resp.status_code >= 400:
            code, message = f"HTTP_{resp.status_code}", resp.text[:300]
            try:
                err = resp.json().get("error", {})
                code, message = err.get("code", code), err.get("message", message)
            except ValueError:
                pass
            raise ApiError(resp.status_code, code, message)
        if raw:
            return resp.content
        if resp.status_code == 204 or not resp.content:
            return {}
        return resp.json()

    # ------------------------------------------------------------------ auth
    def login(self, username: str, password: str) -> dict:
        """POST /auth/login -> {access_token, expires_in, user}. The token is kept on this client."""
        data = self._request("POST", "/auth/login", json_body={"username": username, "password": password})
        self.set_token(data["access_token"])
        return data

    def me(self) -> dict:
        return self._request("GET", "/auth/me")

    def health(self) -> dict:
        return self._request("GET", "/health")

    # ------------------------------------------------------------------ machines
    def list_machines(self, status=None, page=1, page_size=100):
        return self._request("GET", "/machines", params={"status": status, "page": page, "page_size": page_size})

    def get_machine(self, machine_id):
        return normalize_machine_detail(self._request("GET", f"/machines/{machine_id}"))

    def get_predictions(self, machine_id, page=1, page_size=100, **filters):
        return self._request("GET", f"/machines/{machine_id}/predictions",
                             params={"page": page, "page_size": page_size, **filters})

    def create_prediction(self, machine_id, window_size=None):
        body = {"window_size": window_size} if window_size else {}
        return self._request("POST", f"/machines/{machine_id}/predictions", json_body=body)

    def get_sensor_logs(self, machine_id, sensor_type=None, page=1, page_size=100, **filters):
        return self._request("GET", f"/machines/{machine_id}/sensor-logs",
                             params={"sensor_type": sensor_type, "page": page, "page_size": page_size, **filters})

    def sensor_history(self, machine_id, sensors=None) -> pd.DataFrame:
        frames = []
        for sensor in sensors or []:
            items = fetch_all(self.get_sensor_logs, machine_id, sensor_type=sensor)
            if items:
                frames.append(pd.DataFrame(items)[["timestamp", "sensor_type", "value"]])
        if not frames:
            return pd.DataFrame(columns=["timestamp"])
        long = pd.concat(frames)
        wide = long.pivot_table(index="timestamp", columns="sensor_type", values="value").reset_index()
        wide["timestamp"] = pd.to_datetime(wide["timestamp"], utc=True)
        return wide.sort_values("timestamp")

    # ------------------------------------------------------------------ predictions / XAI / what-if
    def get_prediction(self, prediction_id):
        return self._request("GET", f"/predictions/{prediction_id}")

    def get_explanation(self, prediction_id, method="shap", top_k=3):
        """top_k = 0 or None asks for every feature (the UI aggregates them per sensor)."""
        k = top_k if top_k else ALL_FEATURES
        exp = self._request("GET", f"/predictions/{prediction_id}/explanation",
                            params={"method": method, "top_k": k})
        exp.setdefault("method", method)
        if "model_output" not in exp:
            exp["model_output"] = exp.get("base_value", 0.0) + sum(
                float(c["contribution"]) for c in exp.get("contributions", []))
        return exp

    def simulate(self, machine_id, adjustments, roi=None):
        body = {"adjustments": adjustments}
        if roi:
            body["roi"] = {k: roi[k] for k in ("downtime_cost_per_hour", "maintenance_cost",
                                               "avoided_downtime_hours") if k in roi}
        out = normalize_simulation(self._request("POST", f"/machines/{machine_id}/simulations", json_body=body))
        if roi and "roi" not in out:
            from reports.roi import roi_breakdown
            out["roi"] = roi_breakdown(**roi)
        return out

    def sensitivity(self, machine_id, step_fraction=0.10):
        """One simulation per sensor and direction (the API has no batch endpoint)."""
        ranges = training_ranges()
        rows = []
        base = None
        for sensor, (low, high) in ranges.items():
            if not sensor.startswith("sensor_"):
                continue
            offset = step_fraction * (high - low)
            row = {"sensor_type": sensor, "offset": round(offset, 4)}
            for key, sign in (("rul_minus", -1), ("rul_plus", 1)):
                res = self.simulate(machine_id, [{"sensor_type": sensor, "mode": "offset", "value": sign * offset}])
                base = res["baseline"]["rul"]
                row[key] = round(res["simulated"]["rul"] - base, 2)
            row["impact"] = max(abs(row["rul_minus"]), abs(row["rul_plus"]))
            rows.append(row)
        return sorted(rows, key=lambda r: r["impact"], reverse=True)

    # ------------------------------------------------------------------ alerts / thresholds
    def list_alerts(self, machine_id=None, severity=None, status=None, page=1, page_size=100, **filters):
        return self._request("GET", "/alerts", params={"machine_id": machine_id, "severity": severity,
                                                       "status": status, "page": page,
                                                       "page_size": page_size, **filters})

    def get_alert(self, alert_id):
        data = self._request("GET", f"/alerts/{alert_id}")
        if "alert" not in data:  # flat alert object -> {alert, prediction, status_history}
            data = {"alert": {k: v for k, v in data.items() if k not in ("prediction", "status_history", "history")},
                    "prediction": data.get("prediction"),
                    "status_history": data.get("status_history") or data.get("history")}
        if not data.get("status_history"):
            data["status_history"] = self.alert_history(alert_id).get("items", [])
        if not data["alert"].get("status") and data["status_history"]:
            data["alert"]["status"] = data["status_history"][-1]["status"]
        return data

    def acknowledge_alert(self, alert_id):
        return self._request("PUT", f"/alerts/{alert_id}/acknowledge")

    def escalate_alert(self, alert_id, note=None):
        return self._request("PUT", f"/alerts/{alert_id}/escalate", json_body={"note": note} if note else {})

    def alert_history(self, alert_id):
        data = self._request("GET", f"/alerts/{alert_id}/history")
        return data if isinstance(data, dict) else {"items": data}

    def create_maintenance_action(self, alert_id, action_type, description=""):
        return self._request("POST", "/maintenance-actions",
                             json_body={"alert_id": alert_id, "action_type": action_type,
                                        "description": description})

    def list_maintenance_actions(self, machine_id=None, **filters):
        return self._request("GET", "/maintenance-actions", params={"machine_id": machine_id, **filters})

    def list_thresholds(self, machine_id=None):
        data = self._request("GET", "/thresholds", params={"machine_id": machine_id})
        return data if isinstance(data, dict) else {"items": data}

    def update_threshold(self, threshold_id, warning_value, critical_value, reason=""):
        return self._request("PUT", f"/thresholds/{threshold_id}",
                             json_body={"warning_value": warning_value, "critical_value": critical_value,
                                        "reason": reason})

    def list_threshold_changes(self):
        try:
            return self._request("GET", "/threshold-changes", params={"page_size": 100})
        except ApiError as err:
            if err.status in (403, 404):   # operators have no access; older backends lack the endpoint
                return {"items": []}
            raise

    # ------------------------------------------------------------------ assistant (FR-LLM-01)
    def create_chat_session(self, machine_id=None):
        return self._request("POST", "/chat/sessions", json_body={"machine_id": str(machine_id)} if machine_id is not None else {})

    def ask_assistant(self, session_id, question, machine_id=None):
        data = self._request("POST", f"/chat/sessions/{session_id}/ask", json_body={"question": question})
        return {"answer": data["assistant_message"]["content"], "model_used": data["model_used"], "refused": data["refused"]}

    # ------------------------------------------------------------------ reports
    def get_report(self, machine_id, roi=None, date_from=None, date_to=None) -> bytes:
        """GET /reports/machines/{id}?from&to (application/pdf).

        The ROI inputs are sent as extra query parameters so the backend can use them for the
        FR-REP-02 table. If the endpoint is missing, the PDF is built here from API data with the
        same reports/pdf.py code the backend uses.
        """
        params = {"from": _iso_or_none(date_from), "to": _iso_or_none(date_to), **(roi or {})}
        try:
            return self._request("GET", f"/reports/machines/{machine_id}", params=params, raw=True)
        except ApiError as err:
            if err.status not in (404, 405, 501) or err.code == "MACHINE_NOT_FOUND":
                raise
        from reports.pdf import build_pdf, collect_report_data
        return build_pdf(collect_report_data(self, machine_id, roi=roi, date_from=date_from, date_to=date_to))


# ---------------------------------------------------------------------- helpers
def fetch_all(method, *args, page_size=100, max_pages=200, **kwargs) -> list:
    """Follow page / page_size pagination and return every item."""
    items, page = [], 1
    while page <= max_pages:
        data = method(*args, page=page, page_size=page_size, **kwargs)
        batch = data.get("items", data if isinstance(data, list) else [])
        items.extend(batch)
        total = data.get("total") if isinstance(data, dict) else None
        if not batch or len(batch) < page_size or (total is not None and len(items) >= total):
            break
        page += 1
    return items


def _iso_or_none(value):
    if value is None:
        return None
    return pd.Timestamp(value).isoformat()


def normalize_machine_detail(data: dict) -> dict:
    """Accept nested {machine, latest_prediction, latest_readings} or a flat machine object."""
    if "machine" not in data:
        machine = {k: data[k] for k in ("machine_id", "name", "status", "installed_at") if k in data}
        data = {"machine": machine,
                "latest_prediction": data.get("latest_prediction"),
                "latest_readings": data.get("latest_readings", data.get("latest_reading"))}
    readings = data.get("latest_readings") or {}
    if isinstance(readings, list):  # [{sensor_type, value, timestamp}] -> {sensor_type: value}
        readings = {r["sensor_type"]: float(r["value"]) for r in readings if "sensor_type" in r}
    data["latest_readings"] = readings
    return data


def normalize_simulation(out: dict) -> dict:
    """Make sure baseline / simulated / delta carry every field the What-If page shows."""
    for key in ("baseline", "simulated"):
        item = out.setdefault(key, {})
        if not isinstance(item, dict):  # e.g. "baseline_rul": 42.0 style
            item = out[key] = {"rul": float(item)}
        item.setdefault("rul_low", item.get("rul"))
        item.setdefault("rul_high", item.get("rul"))
        item.setdefault("failure_probability", 0.0)
        item.setdefault("anomaly_score", None)
        item.setdefault("severity", "unknown")
    b, s = out["baseline"], out["simulated"]
    delta = out.setdefault("delta", {})
    if not isinstance(delta, dict):
        delta = out["delta"] = {"rul": float(delta)}
    delta.setdefault("rul", s["rul"] - b["rul"])
    delta.setdefault("failure_probability", s["failure_probability"] - b["failure_probability"])
    if delta.get("anomaly_score") is None and None not in (s["anomaly_score"], b["anomaly_score"]):
        delta["anomaly_score"] = s["anomaly_score"] - b["anomaly_score"]
    out.setdefault("stored", False)
    return out


def training_ranges() -> dict:
    """Raw training min/max per kept channel (artifacts/preprocessing_config.json)."""
    cfg = json.loads((ROOT / "artifacts" / "preprocessing_config.json").read_text(encoding="utf-8"))
    return {k: (v["train_min"], v["train_max"]) for k, v in cfg["scaled_column_ranges"].items()}


def get_client(api_url: str | None = None, token: str | None = None):
    """Remote client if the API answers GET /health, else the local backend.

    When the API URL is set but unreachable, the returned LocalBackend carries
    `fallback_reason` so the UI can say why it is in local mode.
    """
    if os.getenv("HEXAMIND_REQUIRE_API", "").lower() == "true":
        raise
    api_url = api_url if api_url is not None else os.getenv("HEXAMIND_API_URL", "")
    token = token or os.getenv("HEXAMIND_API_TOKEN")
    reason = None
    if api_url:
        try:
            client = RemoteClient(api_url, token)
            client.health()
            user, password = os.getenv("HEXAMIND_API_USER"), os.getenv("HEXAMIND_API_PASSWORD")
            if not token and user and password:
                client.login(user, password)
            return client
        except Exception as exc:  # noqa: BLE001 - any failure means "fall back to local mode"
            reason = f"{api_url} not reachable ({getattr(exc, 'code', type(exc).__name__)})"
    backend = LocalBackend()
    backend.fallback_reason = reason
    return backend
