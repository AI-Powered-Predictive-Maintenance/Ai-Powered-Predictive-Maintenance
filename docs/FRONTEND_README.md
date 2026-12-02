# HexaMind – Frontend & UI part (Streamlit, XAI, PDF report, API integration)

Task: 5. Frontend & UI – Streamlit (Fleet Overview, Machine Detail, XAI, Sensitivity Analysis, Alerts),
the PDF Report, and API integration.

## How to merge into the repository

Copy every folder of this zip into the repository root (same paths). Nothing outside these paths is changed.

| Path | What it is |
|---|---|
| `ui/app.py` | Streamlit entry point, role-based menu, API connection |
| `ui/views/` | `login.py`, `fleet.py`, `machine.py`, `xai.py`, `whatif.py`, `alerts.py`, `reports.py` |
| `ui/api_client.py` | REST client for the Stage 4 API (JWT, pagination, error envelope, roles) |
| `ui/local_backend.py` | Same methods as the API, computed from the trained models (used when the API is not running) |
| `ui/components.py` | Shared charts, loaders, sign-in helpers |
| `xai/explainer.py` | SHAP + LIME explanations (FR-UI-02) |
| `reports/pdf.py`, `reports/roi.py`, `reports/labels.py` | PDF diagnostic report (FR-REP-01) and ROI calculator (FR-REP-02) |
| `.streamlit/config.toml` | Dashboard theme |
| `tests/test_ui_backend.py` | 29 tests, named with the TC IDs (TC-06, 09, 10, 11, 14, 15, 17, 18) |

Needs the rest of the repository (`src/`, `models/`, `artifacts/`, `data/raw/`) and these packages
(already in `requirements.txt`): streamlit, plotly, shap, xgboost, torch, reportlab, pypdfium2, requests.
The pages live in `ui/views/`, not `ui/pages/`: Streamlit treats a folder called `pages` next to `app.py` as its old auto-navigation, which skips the sign-in page and crashes with `No module named ui` when a page is opened directly or refreshed. If a `ui/pages/` folder exists in the repo, delete it.

## Run

```bash
pip install -r requirements.txt
streamlit run ui/app.py           # http://localhost:8501
pytest -q tests/test_ui_backend.py
```

## Dashboard details

```bash
streamlit run ui/app.py          # opens http://localhost:8501
```

| Page | Requirement | What it shows | Roles |
|---|---|---|---|
| Sign in | NFR-SEC-01 | `POST /auth/login` (or a JWT + `GET /auth/me`); the menu adapts to the role | – |
| Fleet Overview | FR-UI-01 | KPI tiles, severity / machine-status filters, machine table (click a row -> Machine Detail), highest-risk chart | all |
| Machine Detail | FR-UI-01, FR-UI-02 | RUL trend with 90 % range and thresholds, failure probability, anomaly score, top-3 SHAP drivers, sensor trends, acknowledge / escalate, "Run new prediction" | all (SHAP + new prediction: engineer, admin) |
| XAI Insights | FR-UI-02 | SHAP **or LIME** for any prediction in the history: per-sensor bars, waterfall, feature-level table | engineer, admin |
| Sensitivity Analysis | FR-UI-04, FR-REP-02 | What-if sandbox (set / offset / scale) – RUL, failure probability and anomaly score **update live as sliders move**; live ROI calculator; sensitivity sweep over all sensors | engineer, admin |
| Alerts & Thresholds | FR-UI-03 | Alert queue (acknowledge, escalate, log maintenance action, status history, top-3 drivers) and threshold editing with audit log | all (log action / edit thresholds: engineer, admin) |
| Reports | FR-REP-01, FR-REP-02 | One-click PDF diagnostic report for a chosen period (`from` / `to`) with preview | engineer, admin |

Navigation (NFR-USAB-01): Fleet Overview -> click a machine = 1 click to its status and top-3 SHAP drivers;
"Open full XAI view" = 2 clicks.

**Traceability (Stage 3 / Stage 4, section 10).**

| Requirement | Implemented in | Test case (`tests/test_ui_backend.py`) |
|---|---|---|
| FR-UI-01 | `ui/views/fleet.py`, `ui/views/machine.py` | TC-09 (`test_tc09_*`) |
| FR-UI-02 | `xai/explainer.py` (+ `ui/views/xai.py`) | TC-06 (`test_tc06_*`) |
| FR-UI-03 | `ui/views/alerts.py` (screen; the Threshold Service is backend) | TC-10 (`test_tc10_*`) |
| FR-UI-04 | `ui/views/whatif.py` | TC-11 (`test_tc11_*`) |
| FR-REP-01 | `reports/pdf.py` | TC-14 (`test_tc14_*`) |
| FR-REP-02 | `reports/roi.py` | TC-15 (`test_tc15_*`) |
| NFR-USAB-01 | `ui/` | TC-17 (`test_tc17_*`) |
| NFR-SEC-01 (UI side) | `ui/api_client.py`, `ui/app.py` | TC-18 (`test_tc18_*`) |

**API integration.** All pages call `ui/api_client.py`, which follows the Stage 4 REST contract
(`/auth/login`, `/auth/me`, `/machines`, `/machines/{id}/predictions`, `/predictions/{id}/explanation?method=shap|lime`,
`/machines/{id}/simulations`, `/alerts`, `/maintenance-actions`, `/thresholds`, `/reports/machines/{id}?from&to`,
JWT bearer auth, error envelope, `page` / `page_size` pagination). Responses are normalised, so optional fields
(e.g. `latest_rul_low`, flat vs. nested `GET /machines/{id}` and `GET /alerts/{id}`) do not break the pages.
A `401` (token expired after 60 min) sends the user back to the sign-in page; a `403` shows a role message.
Point it at the backend with:

```bash
export HEXAMIND_API_URL=http://localhost:8000/api/v1
export HEXAMIND_API_TOKEN=<jwt>            # or HEXAMIND_API_USER / HEXAMIND_API_PASSWORD
streamlit run ui/app.py
```

The URL and username / password (or a token) can also be entered on the Sign-in page or in the sidebar
("API connection"). If the API is not set or not reachable,
the app runs in **local mode** (`ui/local_backend.py`): same methods and JSON shapes, computed from the
trained GRU (`models/gru_rul.pt`, MC-dropout 90 % range) on the 100 FD001 test engines, SHAP / LIME from the
XGBoost baseline (`xai/explainer.py`), alert/threshold state in `data/ui_state/state.json`. In local mode:
- there is no login; a "Demo role" box in the sidebar switches between operator / engineer / admin;
- `failure_probability` = P(RUL <= 30 cycles) from the MC-dropout distribution;
- severity = critical if RUL <= 30 or probability >= 0.60, warning if RUL <= 60 or probability >= 0.30 (editable);
- `anomaly_score` is shown as n/a until the Autoencoder (FR-AI-03) is served by the backend.

The first start computes ~10,000 GRU predictions (about 30 s on CPU) and caches them in `data/ui_cache/`.

**PDF for the backend.** `reports/pdf.py` has no Streamlit dependency: the backend can serve
`GET /reports/machines/{id}?from&to` with
`build_pdf(collect_report_data(service, machine_id, roi=..., date_from=..., date_to=...))`, where `service`
exposes the same read methods as the client. The UI also sends the ROI inputs (`downtime_cost_per_hour`,
`avoided_downtime_hours`, `maintenance_cost`, `unplanned_repair_cost`) as query parameters. If the endpoint
is missing, the UI builds the PDF itself from API data. `xai/explainer.py` has no UI dependency either, so the
backend XAI service can reuse `RULExplainer.explain(x, method="shap"|"lime")`.

