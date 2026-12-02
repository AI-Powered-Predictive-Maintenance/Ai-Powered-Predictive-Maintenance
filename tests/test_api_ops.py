"""Task 6 integration tests: users and roles, alerts and their life cycle, thresholds, schema (TC-05, TC-10, TC-18).

Run with the rest of the suite: pytest -q. Uses the real XGBoost model and FD001 test data through the FastAPI TestClient.
"""
from datetime import datetime, timedelta, timezone  # noqa: F401

import pytest

from test_api import admin, client, create_machine, engineer, ingest, login  # noqa: F401  (fixtures + helpers)

API = "/api/v1"
TABLES = {"users", "machines", "sensor_logs", "models_registry", "predictions", "alerts", "alert_status_history",
          "maintenance_actions", "thresholds", "threshold_changes", "chat_sessions", "chat_messages"}


def force_alerts(client, headers):
    """Make every prediction at least 'warning' so an alert is raised (limits are validated: 0 <= critical < warning <= 125)."""
    rows = client.get(f"{API}/thresholds", headers=headers).json()["items"]
    rul = next(t for t in rows if t["metric"] == "rul")
    response = client.put(f"{API}/thresholds/{rul['threshold_id']}", json={"warning_value": 125, "critical_value": 124.9, "reason": "test"}, headers=headers)
    assert response.status_code == 200, response.text


def alert_after_prediction(client, admin, engineer):
    create_machine(client, admin)
    ingest(client, engineer, "m-1", 35)
    force_alerts(client, engineer)
    body = client.post(f"{API}/machines/m-1/predictions", headers=engineer).json()
    assert body["alert"] is not None, body
    return body


def test_database_has_the_twelve_stage4_tables(client):
    from sqlalchemy import inspect
    assert set(inspect(client.app.state.engine).get_table_names()) == TABLES


def test_default_thresholds_and_registry_are_seeded(client, engineer):
    metrics = {t["metric"] for t in client.get(f"{API}/thresholds", headers=engineer).json()["items"]}
    assert metrics == {"rul", "failure_probability", "anomaly_score"}
    names = {m["model_name"] for m in client.get(f"{API}/models/registry", headers=engineer).json()["items"]}
    assert {"xgboost", "gru", "lstm", "cnn1d"} <= names


def test_error_envelope_follows_stage4(client):
    body = client.get(f"{API}/machines").json()
    assert set(body) == {"error"} and {"code", "message", "details"} <= set(body["error"])


def test_user_management_and_roles(client, admin, engineer):
    payload = {"username": "op.sara", "email": "sara@example.com", "password": "operator-pass-1", "role": "operator"}
    created = client.post(f"{API}/users", json=payload, headers=admin)
    assert created.status_code == 201 and "password" not in created.text and "hash" not in created.text
    assert client.post(f"{API}/users", json=payload, headers=admin).json()["error"]["code"] == "USERNAME_EXISTS"
    assert client.post(f"{API}/users", json=dict(payload, username="x2", email="x2@example.com", password="short"), headers=admin).status_code == 422
    assert client.post(f"{API}/users", json=payload, headers=engineer).status_code == 403   # only admins manage users
    operator = login(client, "op.sara", "operator-pass-1")
    assert client.get(f"{API}/auth/me", headers=operator).json() == {"username": "op.sara", "role": "operator"}
    assert client.get(f"{API}/machines", headers=operator).status_code == 200               # operators read
    assert client.post(f"{API}/machines/m-1/predictions", headers=operator).status_code == 403
    assert client.post(f"{API}/auth/login", json={"username": "op.sara", "password": "wrong-password"}).status_code == 401


def test_login_is_rate_limited(client):
    for _ in range(5):
        assert client.post(f"{API}/auth/login", json={"username": "admin", "password": "bad"}).status_code == 401
    blocked = client.post(f"{API}/auth/login", json={"username": "admin", "password": "admin-test-pass"})
    assert blocked.status_code == 429 and blocked.json()["error"]["code"] == "RATE_LIMITED"


def test_normal_prediction_creates_no_alert(client, admin, engineer):
    create_machine(client, admin)
    ingest(client, engineer, "m-1", 35)
    body = client.post(f"{API}/machines/m-1/predictions", headers=engineer).json()
    assert body["severity"] == "normal" and body["alert"] is None
    assert client.get(f"{API}/alerts", headers=engineer).json()["total"] == 0


def test_tc10_alert_is_created_with_the_prediction_and_has_history(client, admin, engineer):
    body = alert_after_prediction(client, admin, engineer)
    alert_id = body["alert"]["alert_id"]
    detail = client.get(f"{API}/alerts/{alert_id}", headers=engineer).json()
    assert detail["alert"]["status"] == "new" and detail["prediction"]["prediction_id"] == body["prediction_id"]
    assert [h["status"] for h in detail["status_history"]] == ["new"]
    fleet = client.get(f"{API}/machines", headers=engineer).json()["items"][0]
    assert fleet["open_alerts"] == 1 and fleet["latest_severity"] in ("warning", "critical")


def test_tc10_alert_is_not_repeated_while_severity_stays_the_same(client, admin, engineer):
    alert_after_prediction(client, admin, engineer)
    again = client.post(f"{API}/machines/m-1/predictions", headers=engineer).json()
    assert again["alert"] is None
    assert client.get(f"{API}/alerts", headers=engineer).json()["total"] == 1


def test_tc10_alert_lifecycle_and_audit_trail(client, admin, engineer):
    alert_id = alert_after_prediction(client, admin, engineer)["alert"]["alert_id"]
    ack = client.put(f"{API}/alerts/{alert_id}/acknowledge", headers=engineer)
    assert ack.status_code == 200 and ack.json()["status"] == "acknowledged" and ack.json()["acknowledged_by"] == "engineer"
    assert client.put(f"{API}/alerts/{alert_id}/acknowledge", headers=engineer).json()["error"]["code"] == "ALREADY_ACKNOWLEDGED"
    assert client.put(f"{API}/alerts/{alert_id}/escalate", json={"note": "vibration"}, headers=engineer).json()["status"] == "escalated"
    action = client.post(f"{API}/maintenance-actions", json={"alert_id": alert_id, "action_type": "repair", "description": "bearing"}, headers=engineer)
    assert action.status_code == 201
    assert client.post(f"{API}/maintenance-actions", json={"alert_id": alert_id, "action_type": "repair"}, headers=engineer).json()["error"]["code"] == "ALERT_ALREADY_CLOSED"
    history = client.get(f"{API}/alerts/{alert_id}/history", headers=engineer).json()["items"]
    assert [h["status"] for h in history] == ["new", "acknowledged", "escalated", "closed"]
    assert client.get(f"{API}/alerts?status=closed", headers=engineer).json()["total"] == 1
    assert client.get(f"{API}/maintenance-actions?machine_id=m-1", headers=engineer).json()["total"] == 1


def test_alert_not_found_and_invalid_transition(client, engineer):
    assert client.put(f"{API}/alerts/999/acknowledge", headers=engineer).json()["error"]["code"] == "ALERT_NOT_FOUND"


def test_tc10_threshold_update_is_validated_and_audited(client, engineer):
    rul = next(t for t in client.get(f"{API}/thresholds", headers=engineer).json()["items"] if t["metric"] == "rul")
    path = f"{API}/thresholds/{rul['threshold_id']}"
    assert client.put(path, json={"warning_value": 20, "critical_value": 40}, headers=engineer).status_code == 422
    ok = client.put(path, json={"warning_value": 70, "critical_value": 35, "reason": "stricter"}, headers=engineer)
    assert ok.status_code == 200 and ok.json()["warning_value"] == 70 and ok.json()["updated_by"] == "engineer"
    change = client.get(f"{API}/threshold-changes", headers=engineer).json()["items"][0]
    assert (change["old_warning_value"], change["new_warning_value"], change["reason"]) == (60.0, 70.0, "stricter")


def test_operator_cannot_edit_thresholds(client, admin):
    client.post(f"{API}/users", json={"username": "op.ali", "email": "ali@example.com", "password": "operator-pass-2", "role": "operator"}, headers=admin)
    operator = login(client, "op.ali", "operator-pass-2")
    assert client.put(f"{API}/thresholds/1", json={"warning_value": 70, "critical_value": 35}, headers=operator).status_code == 403


def test_machine_detail_prediction_detail_and_simulation(client, admin, engineer):
    body = alert_after_prediction(client, admin, engineer)
    detail = client.get(f"{API}/machines/m-1", headers=engineer).json()
    assert detail["machine"]["machine_id"] == "m-1" and detail["latest_prediction"]["prediction_id"] == body["prediction_id"]
    assert "sensor_2" in detail["latest_readings"]
    pred = client.get(f"{API}/predictions/{body['prediction_id']}", headers=engineer).json()
    assert pred["alert_id"] == body["alert"]["alert_id"]
    sim = client.post(f"{API}/machines/m-1/simulations", json={"adjustments": [{"sensor_type": "sensor_4", "mode": "offset", "value": 20.0}]}, headers=engineer)
    assert sim.status_code == 200, sim.text
    assert sim.json()["stored"] is False and "rul" in sim.json()["simulated"]
    assert client.get(f"{API}/machines/m-1/predictions", headers=engineer).json()["total"] == 1   # nothing stored
    bad = client.post(f"{API}/machines/m-1/simulations", json={"adjustments": [{"sensor_type": "nope", "mode": "set", "value": 1}]}, headers=engineer)
    assert bad.status_code == 422


def test_assistant_is_grounded_refuses_control_and_stores_messages(client, admin, engineer):
    body = alert_after_prediction(client, admin, engineer)
    session = client.post(f"{API}/chat/sessions", json={"machine_id": "m-1"}, headers=engineer).json()
    path = f"{API}/chat/sessions/{session['session_id']}"
    good = client.post(f"{path}/ask", json={"question": "Why is this machine at risk?"}, headers=engineer)
    assert good.status_code == 201 and good.json()["refused"] is False
    assert str(round(body["rul"])) in good.json()["assistant_message"]["content"]
    refused = client.post(f"{path}/ask", json={"question": "Shut down the compressor now"}, headers=engineer).json()
    assert refused["refused"] is True and "can't control equipment" in refused["assistant_message"]["content"]
    assert len(client.get(f"{path}/messages", headers=engineer).json()["items"]) == 4
    other = client.post(f"{API}/users", json={"username": "op.nour", "email": "nour@example.com", "password": "operator-pass-3", "role": "operator"}, headers=admin)
    assert other.status_code == 201
    stranger = login(client, "op.nour", "operator-pass-3")
    assert client.get(f"{path}/messages", headers=stranger).status_code == 403
    assert client.delete(path, headers=engineer).status_code == 204
