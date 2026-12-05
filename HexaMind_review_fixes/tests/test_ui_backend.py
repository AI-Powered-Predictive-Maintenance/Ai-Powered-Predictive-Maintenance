"""Tests for the UI integration layer: local backend contract, API client, XAI, ROI, PDF and pages.

Test-case IDs follow the Stage 3 / Stage 4 traceability matrix (section 10):
    TC-06  FR-UI-02   xai/explainer.py (SHAP & LIME)
    TC-09  FR-UI-01   ui/views/fleet.py, ui/views/machine.py
    TC-10  FR-UI-03   alert & threshold management screen
    TC-11  FR-UI-04   ui/views/whatif.py (sandbox simulation)
    TC-14  FR-REP-01  reports/pdf.py
    TC-15  FR-REP-02  reports/roi.py
    TC-17  NFR-USAB-01 navigation: status and XAI within 2 clicks of the fleet view
    TC-18  NFR-SEC-01 (UI side) role-based menu and JWT handling in the API client
"""
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import ui.local_backend as lb
from reports.roi import roi_breakdown
from ui.api_client import ApiError, RemoteClient, fetch_all, get_client


@pytest.fixture(scope="module")
def backend(tmp_path_factory):
    state = tmp_path_factory.mktemp("state") / "state.json"
    lb.STATE_FILE = state  # never touch the real UI state during tests
    return lb.LocalBackend()


# ------------------------------------------------------------------ Stage 4 response shapes
def test_tc09_fleet_matches_stage4_shape(backend):
    page = backend.list_machines()
    assert page["total"] == 100
    item = page["items"][0]
    for key in ("machine_id", "name", "status", "latest_rul", "latest_failure_probability",
                "latest_severity", "open_alerts"):
        assert key in item
    assert {i["latest_severity"] for i in page["items"]} <= {"normal", "warning", "critical"}


def test_tc09_predictions_are_consistent(backend):
    preds = fetch_all(backend.get_predictions, 31)
    assert len(preds) == backend.last_cycle[31] - 29  # one per 30-cycle window
    for p in preds:
        assert 0 <= p["rul_low"] <= p["rul"] + 1e-6 <= p["rul_high"] + 2e-6 <= 125 + 2e-6
        assert 0.0 <= p["failure_probability"] <= 1.0
        assert p["anomaly_score"] is None or 0.0 <= p["anomaly_score"] <= 1.0  # autoencoder (FR-AI-03)


def test_tc10_severity_uses_thresholds(backend):
    assert backend.classify(rul=20, prob=0.0) == "critical"
    assert backend.classify(rul=50, prob=0.0) == "warning"
    assert backend.classify(rul=100, prob=0.0) == "normal"
    assert backend.classify(rul=100, prob=0.7) == "critical"


def test_tc06_shap_is_additive(backend):
    pid = backend.get_machine(31)["latest_prediction"]["prediction_id"]
    exp = backend.get_explanation(pid, method="shap", top_k=3)
    assert exp["explained_model"].startswith("XGBoost")  # labelled: SHAP explains the baseline
    assert len(exp["contributions"]) == 3
    total = exp["base_value"] + sum(c["contribution"] for c in exp["all_contributions"])
    assert total == pytest.approx(exp["model_output"], abs=0.05)
    unit, cycle = divmod(pid, 1000)
    row = backend.features[(backend.features.unit_id == unit) & (backend.features.cycle == cycle)]
    xgb_pred = float(backend.xgb.point_model.predict(row[backend.feature_order].to_numpy("float32"))[0])
    assert exp["model_output"] == pytest.approx(xgb_pred, abs=0.05)


def test_tc06_default_explanation_is_integrated_gradients_on_the_gru(backend):
    """Reviewer item: the displayed RUL comes from the GRU, so the default explanation must too."""
    pid = backend.get_machine(31)["latest_prediction"]["prediction_id"]
    exp = backend.get_explanation(pid, top_k=3)
    assert exp["method"] == "ig" and exp["explained_model"].startswith("GRU")
    assert len(exp["contributions"]) == 3
    total = exp["base_value"] + sum(c["contribution"] for c in exp["all_contributions"])
    assert total == pytest.approx(exp["model_prediction"], abs=0.5)  # completeness of IG


def test_tc11_simulation_without_changes_has_zero_delta(backend):
    res = backend.simulate(31, [])
    assert res["delta"]["rul"] == 0
    assert res["stored"] is False


def test_tc11_simulation_rejects_unknown_sensor(backend):
    with pytest.raises(ApiError) as err:
        backend.simulate(31, [{"sensor_type": "sensor_1", "mode": "offset", "value": 1}])
    assert err.value.status == 422


def test_tc10_alert_lifecycle(backend):
    alert = backend.list_alerts(status="new")["items"][0]
    aid = alert["alert_id"]
    assert backend.acknowledge_alert(aid)["status"] == "acknowledged"
    with pytest.raises(ApiError) as err:
        backend.acknowledge_alert(aid)
    assert err.value.code == "ALREADY_ACKNOWLEDGED"
    assert backend.escalate_alert(aid, "check bearings")["status"] == "escalated"
    backend.create_maintenance_action(aid, "inspection", "borescope")
    statuses = [h["status"] for h in backend.alert_history(aid)["items"]]
    assert statuses == ["new", "acknowledged", "escalated", "closed"]
    with pytest.raises(ApiError):
        backend.create_maintenance_action(aid, "repair")


def test_tc10_threshold_update_is_validated_and_audited(backend):
    with pytest.raises(ApiError):
        backend.update_threshold(1, warning_value=20, critical_value=40, reason="wrong order")
    before = len(backend.list_alerts()["items"])
    backend.update_threshold(1, warning_value=80, critical_value=30, reason="test")
    assert backend.list_threshold_changes()["items"][0]["new_warning_value"] == 80
    assert len(backend.list_alerts()["items"]) >= before
    backend.update_threshold(1, warning_value=60, critical_value=30, reason="restore")


def test_tc09_unknown_machine_is_404(backend):
    with pytest.raises(ApiError) as err:
        backend.get_machine(999)
    assert err.value.code == "MACHINE_NOT_FOUND"


def test_tc14_pdf_report(backend):
    pdf = backend.get_report(31)
    assert pdf[:4] == b"%PDF" and len(pdf) > 20_000


def test_tc11_sensitivity_sweep(backend):
    rows = backend.sensitivity(31, 0.1)
    assert len(rows) == 15 and rows[0]["impact"] >= rows[-1]["impact"]


# ------------------------------------------------------------------ ROI
def test_tc15_roi_math():
    roi = roi_breakdown(downtime_cost_per_hour=1000, avoided_downtime_hours=10, maintenance_cost=4000,
                        unplanned_repair_cost=6000, failure_probability=0.5)
    assert roi["unplanned_failure_cost"] == 16000
    assert roi["net_savings"] == 12000
    assert roi["roi_percent"] == 300.0
    assert roi["expected_savings"] == 4000
    with pytest.raises(ValueError):
        roi_breakdown(downtime_cost_per_hour=-1, avoided_downtime_hours=1, maintenance_cost=1)


# ------------------------------------------------------------------ remote client
class _Resp:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.content = json.dumps(payload).encode()
        self.text = self.content.decode()

    def json(self):
        return self._payload


def test_tc18_remote_client_paths_auth_and_errors(monkeypatch):
    calls = []

    def fake_request(self, method, url, params=None, json=None, timeout=None):
        calls.append((method, url, params, json, dict(self.headers)))
        if url.endswith("/alerts/7/acknowledge"):
            return _Resp(409, {"error": {"code": "ALREADY_ACKNOWLEDGED", "message": "done"}})
        page = (params or {}).get("page", 1)
        return _Resp(200, {"items": [{"machine_id": page}] * (100 if page == 1 else 3), "total": 103})

    import requests
    monkeypatch.setattr(requests.Session, "request", fake_request)
    client = RemoteClient("http://api/api/v1/", token="abc")
    items = fetch_all(client.list_machines)
    assert len(items) == 103
    method, url, params, _, headers = calls[0]
    assert (method, url) == ("GET", "http://api/api/v1/machines")
    assert headers["Authorization"] == "Bearer abc"
    with pytest.raises(ApiError) as err:
        client.acknowledge_alert(7)
    assert err.value.code == "ALREADY_ACKNOWLEDGED" and err.value.status == 409


def test_get_client_falls_back_to_local(monkeypatch, tmp_path):
    monkeypatch.setattr(lb, "STATE_FILE", tmp_path / "state.json")
    client = get_client("http://127.0.0.1:9/api/v1")  # nothing listens on port 9
    assert client.mode == "local"


# ------------------------------------------------------------------ section 10 traceability
def test_section10_files_exist():
    for rel in ("ui/views/fleet.py", "ui/views/machine.py", "ui/views/whatif.py", "xai/explainer.py",
                "reports/pdf.py", "reports/roi.py"):
        assert (ROOT / rel).is_file(), rel


# ------------------------------------------------------------------ TC-06 LIME
def test_tc06_lime_explanation_shape_and_additivity(backend):
    pid = backend.get_machine(31)["latest_prediction"]["prediction_id"]
    exp = backend.get_explanation(pid, method="lime", top_k=3)
    assert exp["method"] == "lime" and len(exp["contributions"]) == 3
    assert len(exp["all_contributions"]) == len(backend.feature_order)
    total = exp["base_value"] + sum(c["contribution"] for c in exp["all_contributions"])
    assert total == pytest.approx(exp["model_output"], abs=0.05)
    assert exp["model_output"] == pytest.approx(exp["surrogate_prediction"], abs=0.05)
    assert -1.0 <= exp["fidelity_r2"] <= 1.0
    again = backend.get_explanation(pid, method="lime", top_k=3)
    assert again["contributions"] == exp["contributions"]  # reproducible (fixed seed)
    with pytest.raises(ApiError) as err:
        backend.get_explanation(pid, method="attention")
    assert err.value.status == 422


# ------------------------------------------------------------------ TC-11 sandbox
def test_tc11_simulation_does_not_touch_live_data(backend):
    before = backend.predictions.copy()
    raw_before = backend.raw.copy()
    res = backend.simulate(31, [{"sensor_type": "sensor_11", "mode": "offset", "value": 0.5},
                                {"sensor_type": "sensor_4", "mode": "scale", "value": 1.01},
                                {"sensor_type": "sensor_7", "mode": "set", "value": 553.0}])
    assert res["stored"] is False and res["delta"]["rul"] != 0
    assert backend.predictions.equals(before) and backend.raw.equals(raw_before)


# ------------------------------------------------------------------ TC-14 report period
def test_tc14_report_period_filters_trend_and_alerts(backend):
    from reports.pdf import build_pdf, collect_report_data
    full = collect_report_data(backend, 31)
    ts = sorted(p["predicted_at"] for p in full["predictions"])
    mid_day = ts[len(ts) // 2][:10]
    part = collect_report_data(backend, 31, date_from=mid_day, date_to=mid_day)
    assert 0 < len(part["predictions"]) < len(full["predictions"])
    assert all(p["predicted_at"][:10] == mid_day for p in part["predictions"])
    assert all(a["created_at"][:10] == mid_day for a in part["alerts"])
    assert build_pdf(part)[:4] == b"%PDF"
    with pytest.raises(ApiError):
        backend.get_report(999)


# ------------------------------------------------------------------ TC-18 roles (UI side)
def test_tc18_role_permissions():
    from ui.api_client import can
    assert can("operator", "acknowledge") and can("operator", "escalate")
    for perm in ("explanations", "simulations", "thresholds", "reports"):
        assert not can("operator", perm)
        assert can("engineer", perm) and can("admin", perm)
    assert can("admin", "models") and not can("engineer", "models")
    assert not can(None, "read")


# ------------------------------------------------------------------ remote response normalisation
def test_remote_client_normalises_flat_responses(monkeypatch):
    import requests
    pdf_calls = []

    def fake_request(self, method, url, params=None, json=None, timeout=None):
        if "/reports/machines/" in url:
            pdf_calls.append(params)
            resp = _Resp(200, {})
            resp.content = b"%PDF-1.4 backend"
            return resp
        if url.endswith("/machines/5"):
            return _Resp(200, {"machine_id": 5, "name": "Pump-05", "status": "running",
                               "latest_prediction": None,
                               "latest_readings": [{"sensor_type": "sensor_2", "value": 642.1,
                                                    "timestamp": "2026-11-01T00:00:00Z"}]})
        if url.endswith("/alerts/9"):
            return _Resp(200, {"alert_id": 9, "machine_id": 5, "severity": "warning", "message": "m"})
        if url.endswith("/alerts/9/history"):
            return _Resp(200, [{"status": "new"}, {"status": "acknowledged"}])
        if url.endswith("/simulations"):
            return _Resp(200, {"baseline": {"rul": 50.0}, "simulated": {"rul": 40.0}, "roi_savings": 1.0})
        if url.endswith("/predictions/3/explanation"):
            assert params["top_k"] == 62 and params["method"] == "lime"
            return _Resp(200, {"base_value": 100.0, "contributions": [{"feature": "sensor_11", "contribution": -5.0}]})
        return _Resp(404, {"error": {"code": "NOT_FOUND", "message": url}})

    monkeypatch.setattr(requests.Session, "request", fake_request)
    client = RemoteClient("http://api/api/v1", token="t")
    detail = client.get_machine(5)
    assert detail["machine"]["name"] == "Pump-05" and detail["latest_readings"] == {"sensor_2": 642.1}
    alert = client.get_alert(9)
    assert alert["alert"]["status"] == "acknowledged" and len(alert["status_history"]) == 2
    sim = client.simulate(5, [])
    assert sim["delta"]["rul"] == -10.0 and sim["simulated"]["rul_low"] == 40.0
    exp = client.get_explanation(3, method="lime", top_k=0)
    assert exp["model_output"] == 95.0
    pdf = client.get_report(5, roi={"downtime_cost_per_hour": 1.0}, date_from="2026-11-01", date_to="2026-11-02")
    assert pdf.startswith(b"%PDF")
    assert pdf_calls[0]["from"].startswith("2026-11-01") and pdf_calls[0]["downtime_cost_per_hour"] == 1.0


# ------------------------------------------------------------------ pages run (TC-09, TC-11, TC-17)
def _run_page(page: str, role: str = "engineer", **state):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "ui" / "views" / page), default_timeout=300)
    at.session_state["api_url"] = ""
    at.session_state["demo_role"] = role
    for k, val in state.items():
        at.session_state[k] = val
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


@pytest.fixture(scope="module")
def warm_cache(backend):
    return backend  # LocalBackend has built data/ui_cache predictions before the page tests


@pytest.mark.parametrize("page", ["fleet.py", "machine.py", "xai.py", "whatif.py", "alerts.py", "reports.py"])
def test_tc09_tc11_pages_render_without_errors(warm_cache, page):
    _run_page(page)


def test_tc17_machine_detail_shows_status_and_top3_drivers(warm_cache):
    at = _run_page("machine.py", machine_id=31)
    labels = [m.label for m in at.metric]
    assert {"Predicted RUL", "90 % range", "Failure probability", "Anomaly score"} <= set(labels)
    assert any("Top 3 drivers" in md.value for md in at.markdown)


def test_tc11_whatif_updates_when_slider_moves(warm_cache):
    at = _run_page("whatif.py", machine_id=31)
    scenario = next(m for m in at.metric if m.label == "Scenario RUL")
    assert scenario.delta.startswith("+0.0")
    at.slider(key="adj_off_sensor_11").set_value(at.slider(key="adj_off_sensor_11").max).run()
    assert not at.exception
    scenario = next(m for m in at.metric if m.label == "Scenario RUL")
    assert not scenario.delta.startswith("+0.0")  # changed without pressing any button


def test_tc18_operator_cannot_open_engineer_pages(warm_cache):
    at = _run_page("xai.py", role="operator")
    assert any("cannot use this screen" in w.value for w in at.warning)
