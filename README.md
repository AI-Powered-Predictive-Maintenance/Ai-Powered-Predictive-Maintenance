# HexaMind – NASA C-MAPSS FD001

HexaMind is a machine predictive-maintenance project using the NASA C-MAPSS FD001 turbofan engine dataset. The repository contains data preprocessing, rolling feature engineering, engine-level validation utilities, RUL prediction models with uncertainty quantification, and a raw-data replay client for the backend API.

## Repository layout

```
HexaMind/
├── app/                 FastAPI backend (auth, users, machines, sensor logs, predictions, alerts, thresholds, chat, MLflow hooks)
├── src/                 data pipeline, features, serving recipe, RUL models, alert_logic.py, assistant.py, replay client, train.py
├── ui/ xai/ reports/    Streamlit dashboard, SHAP / LIME, PDF report and ROI
├── deploy/              Hugging Face Spaces deployment
├── anomaly_detection/   autoencoder training and evaluation
├── evaluation/          model comparison on validation and test data
├── explainability/      SHAP analysis
├── drift_monitor/       PSI and KS drift checks
├── scripts/             seed_machines.py, get_token.py, log_to_mlflow.py, check_release.py
├── artifacts/           scaler, preprocessing config, feature order, golden example (committed)
├── data/                raw/ (committed), splits/ (committed), processed/ and features/ (generated)
├── models/              gru_rul.pt, xgboost_rul*.json, training_summary.json (committed)
├── results/             autoencoder and drift outputs
├── notebooks/, docs/, tests/
├── Dockerfile (API), Dockerfile.ui (dashboard), docker-compose.yml, docker/mlflow/Dockerfile
├── .github/workflows/ci.yml
├── requirements.txt, requirements-api.txt, requirements-ui.txt, requirements-dev.txt, .env.example
└── README.md
```

## Dataset

Source: NASA Prognostics Center of Excellence (PCoE) Data Set Repository: https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

Place these files in `data/raw/`:
- `train_FD001.txt`
- `test_FD001.txt`
- `RUL_FD001.txt`

## Setup

Python 3.12.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
```

`requirements.txt` holds the ML pipeline, `requirements-api.txt` the backend, `requirements-dev.txt` both plus the test tools.

## Run the pipeline

Run everything from the repository root.

```bash
python src/download.py
python src/preprocessing.py
python src/features.py
python src/train.py
python evaluation/evaluation.py
python anomaly_detection/train_autoencoder.py --feature_set engineered
python anomaly_detection/evaluate_ae_validation.py
python anomaly_detection/evaluate_autoencoder.py
python explainability/shap_analysis.py
python drift_monitor/drift_monitor.py
pytest -q
```

`python src/export_golden_example.py` is only needed if the pipeline changed.

Preprocessing validates the required schema, numeric and finite values, positive integer engine/cycle IDs, non-negative sensor readings, duplicate engine-cycle pairs, and strictly increasing cycle order. The supplied dataset specification does not define upper physical bounds for every channel, so no unsupported per-sensor upper limits are invented. It calculates constant columns from the training partition only, applies the same dropped-column list to validation and test, and fits `MinMaxScaler` on training rows only. The scaler, the dropped-column list and the model input order are saved under `artifacts/` (committed); reproducible train/validation/test engine IDs and the five GroupKFold folds are saved under `data/splits/` and should be shared/committed. Generated processed/features data are intentionally excluded from Git.

## Backend API

Configuration comes from environment variables. Copy `.env.example` to `.env` and replace every `CHANGE_ME`. `.env` is git-ignored.

### Run with Docker

```bash
cp .env.example .env
docker compose up --build
```

This starts PostgreSQL, MLflow (http://localhost:5000), the API (http://localhost:8000, interactive docs at `/docs`) and the dashboard (http://localhost:8501).

### Run without Docker

```bash
export JWT_SECRET=<long random string> ADMIN_PASSWORD=<password> ENGINEER_PASSWORD=<password>
uvicorn app.main:app --port 8000
```

Without `DATABASE_URL` the API uses a local SQLite file. Set `AUTH_ENABLED=false` only for local development.

### Load data and get a prediction

```bash
export HEXAMIND_API_URL=http://localhost:8000/api/v1
export ADMIN_PASSWORD=<password> ENGINEER_PASSWORD=<password>
python scripts/seed_machines.py
export HEXAMIND_API_TOKEN=$(python scripts/get_token.py)
python src/replay.py --units 1
curl -X POST -H "Authorization: Bearer $HEXAMIND_API_TOKEN" "$HEXAMIND_API_URL/machines/engine-001/predictions"
```

Replay each engine once per database: re-sending the same cycles returns `422` because timestamps would collide. Use `docker compose down -v` to start clean.

### Endpoints (prefix `/api/v1`)

Roles: **operator** (read, acknowledge, escalate, assistant) < **engineer** (adds ingestion, predictions, explanations, simulations,
thresholds, maintenance actions) < **admin** (adds users, machines, model activation). Lists are paged: `page`, `page_size`
and return `{items, total, page, page_size}`.

| Method | Path | Role | Purpose |
|---|---|---|---|
| GET | `/health` (also `/api/v1/health`) | none | API, database and model status |
| POST | `/auth/login` | none | JWT + user; 5 failed logins per minute per user and client -> `429 RATE_LIMITED` |
| GET | `/auth/me` | operator | caller profile |
| GET, POST, PUT, DELETE | `/users`, `/users/{id}` | admin | user management (PBKDF2 password hash, never returned) |
| GET | `/models`, `/models/registry` | engineer / operator | available models, registry rows |
| PUT | `/models/{id}/activate` | admin | switch the active model without redeploying |
| GET, POST | `/machines` | operator / admin | fleet with latest RUL, severity, open alerts |
| GET, PUT, DELETE | `/machines/{id}` | operator / admin | machine detail with latest prediction and readings |
| POST, GET | `/machines/{id}/sensor-logs` | engineer / operator | ingest or read raw readings |
| POST, GET | `/machines/{id}/predictions` | engineer / operator | RUL with 90% interval, failure probability, severity; a **warning/critical** result creates an alert in the same transaction. Optional `model`, `window_size` |
| GET | `/predictions/{id}`, `/predictions/{id}/explanation?method=shap\|lime&top_k=3` | operator / engineer | prediction detail, SHAP / LIME drivers |
| POST | `/machines/{id}/simulations` | engineer | what-if sandbox + ROI (nothing stored) |
| GET | `/alerts`, `/alerts/{id}`, `/alerts/{id}/history` | operator | alert queue, detail, status history |
| PUT | `/alerts/{id}/acknowledge`, `/alerts/{id}/escalate` | operator | life cycle `new -> acknowledged -> escalated -> closed` |
| POST, GET | `/maintenance-actions` | engineer / operator | logging a repair closes the alert |
| GET, PUT | `/thresholds`, `/thresholds/{id}`, `/threshold-changes` | operator / engineer | configurable limits with an audit trail |
| POST, GET, DELETE | `/chat/sessions`, `/chat/sessions/{id}/messages`, `/chat/sessions/{id}/ask` | operator | maintenance assistant (guardrails, grounded answers) |

Errors use one envelope: `{"error": {"code", "message", "details": [{"field", "issue"}]}}`. Codes: `VALIDATION_ERROR` 422,
`BATCH_TOO_LARGE` 413, `MACHINE_NOT_FOUND` / `ALERT_NOT_FOUND` / `USER_NOT_FOUND` 404, `INSUFFICIENT_DATA` 422,
`UNAUTHENTICATED` and `INVALID_TOKEN` 401, `INVALID_CREDENTIALS` 401, `FORBIDDEN` 403, `RATE_LIMITED` 429,
`ALREADY_ACKNOWLEDGED` / `INVALID_TRANSITION` / `ALERT_ALREADY_CLOSED` / `USERNAME_EXISTS` 409, `MODEL_UNAVAILABLE` 503.
The input rules are in `docs/API_INPUT_CONTRACT.md`.

### Database (PostgreSQL, 12 tables)

`users`, `machines`, `sensor_logs`, `models_registry`, `predictions`, `alerts`, `alert_status_history`, `maintenance_actions`,
`thresholds`, `threshold_changes`, `chat_sessions`, `chat_messages` - defined once in `app/db.py` (SQLAlchemy) and created at start-up.
Enumerations are CHECK constraints, so the same schema runs on PostgreSQL (Docker) and SQLite (tests). Machine ids are strings
(`engine-001`) instead of integers; this is the only deviation from the Stage 4 ERD.

### Alert logic

`src/alert_logic.py` (pure Python, shared by the API and the dashboard): failure probability = P(RUL <= 30) from the Monte-Carlo
dropout distribution; severity = the worst of RUL, failure probability and anomaly score against the configurable thresholds
(defaults: RUL 60 / 30, probability 0.30 / 0.60, anomaly 0.60 / 0.85); an alert is raised only when severity **rises**.

### MLflow

```bash
python scripts/log_to_mlflow.py --tracking-uri http://localhost:5000
```

Logs every run from `models/training_summary.json` (parameters, validation and test metrics, model file) and the rows of `evaluation/results/evaluation_metrics.csv`. Without `--tracking-uri` it writes to a local `mlflow.db`. Set `MLFLOW_LOG_PREDICTIONS=true` to also log each served prediction.

### CI

`.github/workflows/ci.yml` installs the dependencies, runs the pipeline and `pytest`, then builds the Docker image and checks `/health`.

## Model Training & Evaluation

`src/train.py` (backed by `src/models/rul.py`) trains and evaluates four Remaining Useful Life (RUL) architectures on 30-cycle windows of 62 scaled features (piecewise-linear RUL capped at `125`), producing both point predictions and 90% prediction intervals (`pi90`):

- **XGBoost (`xgboost_rul.json`):** Gradient-boosted trees trained with squared-error point regression and quantile regression (`alpha = 0.05` and `0.95` for the 90% prediction interval) alongside 5-fold `GroupKFold` cross-validation.
- **LSTM, GRU, 1D-CNN (`lstm_rul.pt`, `gru_rul.pt`, `cnn1d_rul.pt`):** PyTorch sequence models trained with Mean Squared Error (`MSELoss`) loss, early stopping on validation RMSE, and Monte Carlo Dropout (`mc_samples = 30`) for 90% uncertainty intervals.

Run training for all models or a specific subset:

```bash
python src/train.py                               # train all 4 models (default: 35 epochs, seed 42)
python src/train.py --models gru lstm --epochs 40 # train selected models
```

### Benchmark Results (`evaluation/results/evaluation_metrics.csv`, produced by `python evaluation/evaluation.py`)

Single source of truth for the numbers in the report, the infographic and the dashboard. `models/training_summary.json` holds the
training-time run of the same models; its values differ slightly (Monte-Carlo dropout sampling), for example the LSTM last-cycle RMSE is 12.48 there and 12.71 here.

| Model | Val RMSE | Val MAE | Test last-cycle RMSE | Test last-cycle MAE | Test last-cycle PI90 coverage |
|---|---|---|---|---|---|
| **GRU** *(selected on validation)* | 10.98 | 8.63 | 13.44 | 9.65 | 86% |
| **LSTM** | 11.38 | 9.13 | 12.71 | 9.58 | 90% |
| **1D-CNN** | 12.69 | 10.18 | 14.13 | 9.83 | 86% |
| **XGBoost** *(baseline)* | 15.80 | 11.57 | 16.86 | 12.11 | 90% |

*O-01 (RMSE <= 16 cycles on the 100 test engines and better than the XGBoost baseline): met by GRU, LSTM and 1D-CNN; XGBoost (16.86) is the baseline.
The model is selected on validation RMSE only (GRU) to avoid test-set leakage; LSTM has the lowest last-cycle test RMSE.*

**Autoencoder (O-02, PR-AUC >= 0.85): not yet reported.** The committed run was produced by an older script (window 5, private scaler) and now lives in
`results/autoencoder_legacy_window5/` (PR-AUC 0.549, target missed). Retrain with the current code before quoting a number:
`python anomaly_detection/train_autoencoder.py --feature_set engineered`, then the two `evaluate_*` scripts and `python evaluation/evaluation.py`.

## Dashboard (Streamlit)

```bash
pip install -r requirements-ui.txt
streamlit run ui/app.py            # http://localhost:8501, local mode: runs the trained models in-process
HEXAMIND_API_URL=http://localhost:8000/api/v1 streamlit run ui/app.py   # talk to the FastAPI backend (sign in on the first page)
```

Pages: Fleet Overview, Machine Detail, XAI Insights (SHAP / LIME), Sensitivity Analysis (what-if + ROI), Alerts & Thresholds,
Reports (PDF) and the Maintenance Assistant. Details and requirement traceability: `docs/FRONTEND_README.md`.
Full stack with one command: `cp .env.example .env && docker compose up --build` (db, mlflow, api :8000, dashboard :8501).

## Maintenance assistant

`src/assistant.py`: input guardrail (refuses commands to operate equipment, prompt injection and off-topic questions) -> grounded
context (RUL, range, probability, severity, open alerts, top SHAP drivers) -> cloud model -> output guardrail. Without `LLM_API_KEY`, or with
`LLM_LOCAL_ONLY=true`, or if the cloud call fails, a deterministic answer is built from the same context (no invented numbers). Keys stay in the backend
environment. See `docs/CHATBOT_GUIDE.md` for the upgrade path (RAG over maintenance manuals, LangChain, local Hugging Face model).

## Infographic

`docs/infographic/hexamind_infographic.png` (and `.html`) is generated from the repository files by `python scripts/make_infographic.py`; every number comes from the evaluation, SHAP and split files, so it stays true after retraining.

## Deployment

`deploy/huggingface/DEPLOY.md` (free public demo of the dashboard) and `docker compose` (full stack). Both images are built in CI.

## Release checklist

`python scripts/check_release.py` verifies the required files, no secrets, `.env` ignored, no machine-specific paths, fixed seeds (42),
the 12 tables, compilation and the raw data. Also run: fresh clone -> `pip install -r requirements-dev.txt` -> `python src/preprocessing.py && python src/features.py` -> `pytest -q`.

## Replay raw data to the backend

Copy `data/machine_mapping.example.json` to `data/machine_mapping.json` and replace the sample values with the real
backend machine IDs. Do not assume NASA `unit_id` equals backend `machine_id`.

```bash
export HEXAMIND_API_URL=http://localhost:8000/api/v1   # Windows PowerShell: $env:HEXAMIND_API_URL = "..."
export HEXAMIND_API_TOKEN=<jwt>                       # optional Bearer token
python src/replay.py --dry-run --units 1 --limit 3    # print a request body, no backend needed
python src/replay.py --units 1 --limit 5 --delay 0.2  # smoke test
python src/replay.py                                  # all 100 test engines
```

The replay posts **one request per engine cycle** to `POST /machines/{machine_id}/sensor-logs` with the Stage 4 body
`{"readings": [{"sensor_type", "value", "timestamp"}, ...]}` (24 raw, unscaled channels sharing one timestamp per cycle).
The API owns validation, scaling and feature generation. Full rules: `docs/API_INPUT_CONTRACT.md`;
real-backend test procedure: `docs/REPLAY_INTEGRATION_CHECKLIST.md`.

## For the backend and model teams (hand-over)

| Need | File |
|---|---|
| Column meanings, units, kept/dropped channels, file layout | `docs/DATA_DICTIONARY.md` |
| What the API must accept and reject | `docs/API_INPUT_CONTRACT.md` |
| Step-by-step raw reading -> 62 model features & `(30, 62)` DL sequence (+ worked example) | `docs/FEATURE_RECIPE.md` |
| Reference implementation of the recipe | `src/serving.py` (`raw_window_to_features`, `raw_window_to_sequence`) |
| Fitted scaler, dropped columns, feature order | `artifacts/scaler.joblib`, `artifacts/preprocessing_config.json`, `artifacts/feature_order.json` |
| Ground truth to verify an implementation | `artifacts/golden_example.json` |
| Train/validation/test engines and 5 GroupKFold folds | `data/splits/` |
| Production model weights & evaluation metrics | `models/gru_rul.pt`, `models/training_summary.json` |

## Feature windows and validation

`src/features.py` uses a 30-cycle window. Every engineered feature (rolling mean, rolling std, EWMA) depends only on the
last 30 cycles of the same engine, so offline training features and online serving features are identical:
- **Tabular inference (`XGBoost`):** requires the latest **30** raw cycles (`raw_window_to_features`) to produce one 62-feature vector.
- **Sequence inference (`GRU`, `LSTM`, `1D-CNN`):** requires the latest **59** raw cycles (`raw_window_to_sequence`) so that each of the 30 consecutive sequence steps is computed from its full 30-cycle rolling history, yielding an exact `(30, 62)` matrix matching offline training.

`create_windows()` builds fixed-length sequences for deep models. `src/validation.py` provides `GroupKFold(5)` splits grouped by `unit_id` to prevent engine leakage.

## Expected output of the pipeline (FD001)

| Dataset | Rows | Engines | Columns (processed) | Columns (features) |
|---|---|---|---|---|
| Train | 16,561 | 80 | 20 | 65 |
| Validation | 4,070 | 20 | 20 | 65 |
| Test | 13,096 | 100 | 20 | 65 |

Dropped from the 26 raw columns (computed on training rows only): `sensor_1`, `sensor_5`, `sensor_10`, `sensor_16`, `sensor_18`, `sensor_19`, and `setting_3`. The remaining 15 sensors each get three features (rolling mean, rolling std, EWMA), i.e. 15 x 3 = 45 feature columns on top of the 20 processed columns (20 + 45 = 65).

## Assumptions and environment

- **Non-negative sensors:** `validate_data()` rejects any negative sensor reading. This is an FD001-specific assumption; change it if another dataset is used.
- **Scaler compatibility:** `scaler.joblib` is saved with scikit-learn `1.9.1` (see `requirements.txt`). Train, save, and serve with this same version, otherwise loading the scaler may warn or behave differently.
- **Test values outside [0, 1]:** the scaler is fitted on training rows only, so a few test readings fall slightly outside [0, 1]. They are not clipped; decide per model whether clipping is needed.

## Tests

```bash
pytest -q
```

| Test file | What it covers |
|---|---|
| `test_pipeline.py`, `test_serving.py`, `test_replay_contract.py` | preprocessing, features, GroupKFold, raw-to-feature recipe, replay contract |
| `test_split_and_scaling.py` | engines never cross train/validation, split reproducible, scaler and RUL cap use training data only |
| `test_alert_logic.py`, `test_security.py`, `test_assistant.py` | severity classifier, alert life cycle, password hashing, guardrails (pure Python) |
| `test_api.py`, `test_api_ops.py` | auth, ingestion, predictions, users and roles, alerts end to end, thresholds audit, 12-table schema, assistant |
| `test_ui_backend.py` | dashboard backend, SHAP / LIME, what-if, PDF report, role-based pages (TC-06 ... TC-18) |
| `test_autoencoder.py`, `test_ae_*.py`, `test_drift.py`, `test_shap_naming.py`, `test_models.py`, `test_latency_and_bundle.py` | autoencoder, drift monitor, SHAP, RUL models, latency |

Generated files in `data/processed/` and `data/features/` are reproducible by running the pipeline; do not commit them.
