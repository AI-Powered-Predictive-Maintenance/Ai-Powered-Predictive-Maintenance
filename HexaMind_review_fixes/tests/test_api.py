import sys
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "src"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from app.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

COLUMNS = ["unit_id", "cycle", "setting_1", "setting_2", "setting_3"] + [f"sensor_{i}" for i in range(1, 22)]
RAW = pd.read_csv(ROOT / "data" / "raw" / "test_FD001.txt", sep=r"\s+", header=None, names=COLUMNS)
CHANNELS = [c for c in COLUMNS if c.startswith(("setting_", "sensor_"))]


def cycle_readings(row, timestamp):
    stamp = timestamp.isoformat().replace("+00:00", "Z")
    return [{"sensor_type": c, "value": float(row[c]), "timestamp": stamp} for c in CHANNELS]


LONG_UNIT = int(RAW.groupby("unit_id").size().idxmax())
ANCHOR = datetime.now(timezone.utc) - timedelta(minutes=300)


def unit_cycles(unit_id, count):
    return RAW[RAW["unit_id"] == unit_id].head(count).reset_index(drop=True)


def make_settings(tmp_path, **overrides):
    values = dict(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        jwt_secret="unit-test-secret-not-for-production-use-0123456789",
        admin_username="admin",
        admin_password="admin-test-pass",
        engineer_username="engineer",
        engineer_password="engineer-test-pass",
        default_model="xgboost",
        mlflow_tracking_uri="",
    )
    values.update(overrides)
    return Settings(**values)


@pytest.fixture()
def client(tmp_path):
    with TestClient(create_app(make_settings(tmp_path))) as test_client:
        yield test_client


def login(client, username, password):
    response = client.post("/api/v1/auth/login", json={"username": username, "password": password})
    assert response.status_code == 200, response.text
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


@pytest.fixture()
def admin(client):
    return login(client, "admin", "admin-test-pass")


@pytest.fixture()
def engineer(client):
    return login(client, "engineer", "engineer-test-pass")


def create_machine(client, admin, machine_id="m-1"):
    response = client.post("/api/v1/machines", json={"machine_id": machine_id, "name": "Engine 1"}, headers=admin)
    assert response.status_code == 201, response.text


def ingest(client, headers, machine_id, count, unit_id=LONG_UNIT, skip=0):
    frame = unit_cycles(unit_id, count)
    assert len(frame) == count
    for index, row in frame.iloc[skip:].iterrows():
        response = client.post(f"/api/v1/machines/{machine_id}/sensor-logs",
                               json={"readings": cycle_readings(row, ANCHOR + timedelta(minutes=index))}, headers=headers)
        assert response.status_code == 201, response.text
    return frame


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["model_loaded"] is True
    assert "xgboost" in body["available_models"]
    assert client.get("/api/v1/health").status_code == 200


def test_login_rejects_wrong_password(client):
    response = client.post("/api/v1/auth/login", json={"username": "admin", "password": "wrong"})
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "INVALID_CREDENTIALS"


def test_login_disabled_when_no_password_is_configured(tmp_path):
    settings = make_settings(tmp_path, admin_password="", engineer_password="")
    with TestClient(create_app(settings)) as test_client:
        response = test_client.post("/api/v1/auth/login", json={"username": "admin", "password": ""})
        assert response.status_code == 401


def test_endpoints_require_token(client):
    response = client.get("/api/v1/machines")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "UNAUTHENTICATED"
    bad = client.get("/api/v1/machines", headers={"Authorization": "Bearer not-a-token"})
    assert bad.status_code == 401
    assert bad.json()["error"]["code"] == "INVALID_TOKEN"


def test_engineer_cannot_create_machines(client, engineer):
    response = client.post("/api/v1/machines", json={"machine_id": "x"}, headers=engineer)
    assert response.status_code == 403
    assert response.json()["error"]["code"] == "FORBIDDEN"


def test_machine_create_list_and_duplicate(client, admin, engineer):
    create_machine(client, admin)
    assert client.post("/api/v1/machines", json={"machine_id": "m-1"}, headers=admin).status_code == 409
    listing = client.get("/api/v1/machines", headers=engineer).json()
    assert listing["total"] == 1
    assert listing["items"][0]["machine_id"] == "m-1" and listing["items"][0]["name"] == "Engine 1"
    assert listing["items"][0]["open_alerts"] == 0 and listing["items"][0]["latest_rul"] is None
    generated = client.post("/api/v1/machines", json={}, headers=admin).json()
    assert generated["machine_id"].startswith("M-")


def test_sensor_logs_unknown_machine(client, engineer):
    response = client.post("/api/v1/machines/nope/sensor-logs", json={"readings": []}, headers=engineer)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MACHINE_NOT_FOUND"


def test_sensor_logs_created(client, admin, engineer):
    create_machine(client, admin)
    row = unit_cycles(1, 1).iloc[0]
    stamp = datetime.now(timezone.utc) - timedelta(minutes=5)
    response = client.post("/api/v1/machines/m-1/sensor-logs", json={"readings": cycle_readings(row, stamp)}, headers=engineer)
    assert response.status_code == 201
    body = response.json()
    assert body["inserted"] == 24
    assert body["last_log_id"] - body["first_log_id"] == 23
    stored = client.get("/api/v1/machines/m-1/sensor-logs?page_size=30", headers=engineer).json()
    assert stored["total"] == 24 and len(stored["items"]) == 24


def test_sensor_logs_reject_duplicates(client, admin, engineer):
    create_machine(client, admin)
    row = unit_cycles(1, 1).iloc[0]
    payload = {"readings": cycle_readings(row, datetime.now(timezone.utc) - timedelta(minutes=5))}
    assert client.post("/api/v1/machines/m-1/sensor-logs", json=payload, headers=engineer).status_code == 201
    again = client.post("/api/v1/machines/m-1/sensor-logs", json=payload, headers=engineer)
    assert again.status_code == 422
    assert again.json()["error"]["code"] == "VALIDATION_ERROR"
    assert len(client.get("/api/v1/machines/m-1/sensor-logs?page_size=100", headers=engineer).json()["items"]) == 24


@pytest.mark.parametrize("mutate,expected_status,expected_code", [
    (lambda r: r.__setitem__(0, {**r[0], "value": "abc"}), 422, "VALIDATION_ERROR"),
    (lambda r: r.__setitem__(0, {**r[0], "sensor_type": "sensor_99"}), 422, "VALIDATION_ERROR"),
    (lambda r: r.__setitem__(3, {**r[3], "value": -1.0}) if r[3]["sensor_type"].startswith("sensor_") else r.__setitem__(5, {**r[5], "value": -1.0}), 422, "VALIDATION_ERROR"),
    (lambda r: r.__setitem__(0, {**r[0], "timestamp": "2026-01-01T00:00:00"}), 422, "VALIDATION_ERROR"),
    (lambda r: r.__setitem__(0, {**r[0], "timestamp": "2999-01-01T00:00:00Z"}), 422, "VALIDATION_ERROR"),
    (lambda r: r.pop(), 422, "VALIDATION_ERROR"),
    (lambda r: r.extend(r * 50), 413, "BATCH_TOO_LARGE"),
])
def test_sensor_logs_contract_violations(client, admin, engineer, mutate, expected_status, expected_code):
    create_machine(client, admin)
    row = unit_cycles(1, 1).iloc[0]
    readings = cycle_readings(row, datetime.now(timezone.utc) - timedelta(minutes=5))
    mutate(readings)
    response = client.post("/api/v1/machines/m-1/sensor-logs", json={"readings": readings}, headers=engineer)
    assert response.status_code == expected_status, response.text
    assert response.json()["error"]["code"] == expected_code
    assert client.get("/api/v1/machines/m-1/sensor-logs", headers=engineer).json()["items"] == []


def test_sensor_logs_reject_nan_literal(client, admin, engineer):
    create_machine(client, admin)
    row = unit_cycles(1, 1).iloc[0]
    readings = cycle_readings(row, datetime.now(timezone.utc) - timedelta(minutes=5))
    import json
    text = json.dumps({"readings": readings}).replace(f'"value": {readings[0]["value"]}', '"value": NaN', 1)
    response = client.post("/api/v1/machines/m-1/sensor-logs", content=text, headers={**engineer, "Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_missing_readings_key(client, admin, engineer):
    create_machine(client, admin)
    response = client.post("/api/v1/machines/m-1/sensor-logs", json={}, headers=engineer)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "VALIDATION_ERROR"


def test_prediction_insufficient_data(client, admin, engineer):
    create_machine(client, admin)
    ingest(client, engineer, "m-1", 10)
    response = client.post("/api/v1/machines/m-1/predictions", headers=engineer)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INSUFFICIENT_DATA"


def test_prediction_no_data(client, admin, engineer):
    create_machine(client, admin)
    response = client.post("/api/v1/machines/m-1/predictions", headers=engineer)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INSUFFICIENT_DATA"


def test_prediction_unknown_machine_and_model(client, admin, engineer):
    assert client.post("/api/v1/machines/nope/predictions", headers=engineer).status_code == 404
    create_machine(client, admin)
    response = client.post("/api/v1/machines/m-1/predictions?model=svm", headers=engineer)
    assert response.status_code == 422


def test_xgboost_prediction_end_to_end(client, admin, engineer):
    create_machine(client, admin)
    ingest(client, engineer, "m-1", 35)
    response = client.post("/api/v1/machines/m-1/predictions", headers=engineer)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model"] == "xgboost"
    assert body["cycles_used"] == 30
    assert 0.0 <= body["rul_lower"] <= body["rul_mean"] <= body["rul_upper"] <= 125.0
    assert body["latency_ms"] >= 0
    history = client.get("/api/v1/machines/m-1/predictions", headers=engineer).json()
    assert history["total"] == 1
    assert history["items"][0]["prediction_id"] == body["prediction_id"]


def test_prediction_matches_offline_pipeline(client, admin, engineer):
    from serving import load_artifacts, raw_window_to_features
    from models.rul import XGBoostRULModel

    create_machine(client, admin)
    frame = ingest(client, engineer, "m-1", 40)
    artifacts = load_artifacts(ROOT / "artifacts")
    vector = raw_window_to_features(frame[CHANNELS], artifacts, min_rows=30)
    order = artifacts["model_feature_columns"]
    expected = XGBoostRULModel.load(str(ROOT / "models" / "xgboost_rul.json")).predict_with_uncertainty(
        np.asarray([[vector[c] for c in order]], dtype=np.float32))
    body = client.post("/api/v1/machines/m-1/predictions", headers=engineer).json()
    assert body["rul_mean"] == pytest.approx(float(expected["rul_mean"][0]), abs=1e-3)


def test_sequence_models_receive_30x62_input(client, admin, engineer):
    class FakeSequenceModel:
        def __init__(self):
            self.shapes = []

        def predict_with_uncertainty(self, X, n_samples=None):
            self.shapes.append(X.shape)
            return {"rul_mean": np.array([80.0]), "rul_std": np.array([5.0]),
                    "rul_lower": np.array([72.0]), "rul_upper": np.array([88.0])}

    fake = FakeSequenceModel()
    service = client.app.state.model_service
    service._models["gru"] = {"model": fake, "lock": threading.Lock()}
    create_machine(client, admin)
    ingest(client, engineer, "m-1", 20)
    too_short = client.post("/api/v1/machines/m-1/predictions?model=gru", headers=engineer)
    assert too_short.status_code == 422
    assert too_short.json()["error"]["code"] == "INSUFFICIENT_DATA"
    ingest(client, engineer, "m-1", 58, skip=20)
    short = client.post("/api/v1/machines/m-1/predictions?model=gru", headers=engineer)
    assert short.status_code == 200, short.text  # 30-58 cycles: whole history, like offline training
    assert short.json()["cycles_used"] == 58 and short.json()["short_history"] is True
    ingest(client, engineer, "m-1", 70, skip=58)
    response = client.post("/api/v1/machines/m-1/predictions?model=gru", headers=engineer)
    assert response.status_code == 200, response.text
    assert response.json()["cycles_used"] == 59 and response.json()["short_history"] is False
    assert fake.shapes == [(1, 30, 62), (1, 30, 62)]


def test_prediction_returns_anomaly_score_matching_the_autoencoder(client, admin, engineer):
    """Reviewer item: anomaly_score was always null. It must be served, in [0, 1], and equal the
    autoencoder run offline on the same 30 cycles (no silently zero-filled features)."""
    import json as _json

    import torch
    from anomaly_detection.autoencoder import Autoencoder
    from serving import load_artifacts, raw_window_to_features

    ae_dir = ROOT / "results" / "autoencoder"
    if not (ae_dir / "autoencoder.pt").is_file():
        pytest.skip("autoencoder not trained")
    create_machine(client, admin)
    frame = ingest(client, engineer, "m-1", 40)
    body = client.post("/api/v1/machines/m-1/predictions", headers=engineer).json()
    assert body["anomaly_score"] is not None and 0.0 <= body["anomaly_score"] <= 1.0

    config = _json.loads((ae_dir / "config.json").read_text())
    names = _json.loads((ae_dir / "feature_names.json").read_text())
    vector = raw_window_to_features(frame[CHANNELS], load_artifacts(ROOT / "artifacts"), min_rows=30)
    assert set(names) <= set(vector)
    model = Autoencoder(config["input_dim"], config["latent_dim"])
    model.load_state_dict(torch.load(ae_dir / "autoencoder.pt", map_location="cpu"))
    expected = float(model.normalized_score(torch.tensor([[vector[n] for n in names]]), config["threshold"])[0])
    assert body["anomaly_score"] == pytest.approx(expected, abs=1e-3)
    history = client.get("/api/v1/machines/m-1/predictions", headers=engineer).json()["items"][0]
    assert history["anomaly_score"] == pytest.approx(body["anomaly_score"], abs=1e-6)


def test_models_endpoint(client, engineer):
    body = client.get("/api/v1/models", headers=engineer).json()
    assert body["default"] == "xgboost"
    assert body["best_by_validation"] == "gru"
    assert body["required_cycles"]["gru"] == 59
    assert body["required_cycles"]["xgboost"] == 30


def test_auth_can_be_disabled_for_local_development(tmp_path):
    settings = make_settings(tmp_path, auth_enabled=False)
    with TestClient(create_app(settings)) as test_client:
        assert test_client.get("/api/v1/machines").status_code == 200
