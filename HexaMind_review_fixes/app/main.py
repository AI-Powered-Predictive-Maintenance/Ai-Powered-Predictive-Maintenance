import json
import logging
import time
from contextlib import asynccontextmanager
from uuid import uuid4

from fastapi import Body, Depends, FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from . import ops, tracking
from .auth import LoginLimiter, create_token, require_role, verify_credentials
from .config import Settings, get_settings
from .db import Machine, Prediction, SensorLog, as_utc, init_db, make_engine, make_session_factory, seed_defaults
from .deps import get_model_service, get_session, get_settings_dep
from .errors import ApiError
from .model_service import MODEL_FILES, ContractError, ModelService, ModelUnavailable, required_rows, validate_readings


import alert_logic  # noqa: E402  (src/ is on sys.path after app.model_service is imported)

log = logging.getLogger("hexamind.api")
API_PREFIX = "/api/v1"
MAX_WINDOW = 500


def envelope(code, message, details=None):
    """Stage 4 error envelope: {"error": {"code", "message", "details": [{"field", "issue"}]}}."""
    return {"error": {"code": code, "message": message, "details": details or []}}


class LoginRequest(BaseModel):
    username: str
    password: str


class MachineCreate(BaseModel):
    machine_id: str | None = Field(default=None, min_length=1, max_length=64, pattern=r"^[A-Za-z0-9._-]+$")
    name: str = Field(default="", max_length=128)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine = make_engine(settings.database_url)
        init_db(engine)
        app.state.engine = engine
        app.state.session_factory = make_session_factory(engine)
        app.state.model_service = ModelService(settings.models_dir, settings.artifacts_dir, settings.default_model)
        app.state.model_ready = app.state.model_service.warm_up()
        app.state.login_limiter = LoginLimiter()
        seed_defaults(app.state.session_factory, sorted(MODEL_FILES), settings.default_model, alert_logic.DEFAULT_THRESHOLDS)
        if not settings.auth_enabled:
            log.warning("AUTH_ENABLED=false: every request is treated as admin")
        elif not (settings.admin_password or settings.engineer_password):
            log.warning("No ADMIN_PASSWORD or ENGINEER_PASSWORD set: nobody can log in")
        tracking.configure(settings)
        yield
        engine.dispose()

    app = FastAPI(title="HexaMind Predictive Maintenance API", version="1.0.0", lifespan=lifespan)
    app.state.settings = settings

    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=envelope(exc.code, exc.message))

    @app.exception_handler(ContractError)
    async def contract_error_handler(request: Request, exc: ContractError):
        return JSONResponse(status_code=exc.http_status, content=envelope(exc.code, str(exc)))

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable_handler(request: Request, exc: ModelUnavailable):
        return JSONResponse(status_code=503, content=envelope("MODEL_UNAVAILABLE", str(exc)))

    @app.exception_handler(RequestValidationError)
    async def validation_handler(request: Request, exc: RequestValidationError):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", []) if p != "body")
        message = f"{where}: {first.get('msg', 'invalid request')}".strip(": ")
        return JSONResponse(status_code=422, content=envelope("VALIDATION_ERROR", message, [{"field": where, "issue": first.get("msg", "invalid")}]))

    def health(request: Request, session=Depends(get_session), service=Depends(get_model_service)):
        try:
            session.execute(text("SELECT 1"))
            database = "ok"
        except Exception:
            database = "unavailable"
        ready = bool(request.app.state.model_ready)
        status = "ok" if ready and database == "ok" else "degraded"
        return {"status": status, "database": database, "model_loaded": ready, "default_model": service.default_model,
                "available_models": service.available()}

    app.add_api_route("/health", health, methods=["GET"], tags=["system"])
    app.add_api_route(f"{API_PREFIX}/health", health, methods=["GET"], tags=["system"])

    @app.post(f"{API_PREFIX}/auth/login", tags=["auth"])
    def login(body: LoginRequest, request: Request, session=Depends(get_session), settings: Settings = Depends(get_settings_dep)):
        limiter = request.app.state.login_limiter
        key = f"{body.username}|{request.client.host if request.client else '-'}"
        now = time.monotonic()
        if limiter.blocked(key, now):
            raise ApiError("RATE_LIMITED", "too many failed logins; try again in a minute", 429)
        role = verify_credentials(settings, body.username, body.password, session)
        if role is None:
            limiter.record_failure(key, now)
            raise ApiError("INVALID_CREDENTIALS", "Wrong username or password", 401)
        limiter.reset(key)
        return {"access_token": create_token(settings, body.username, role), "token_type": "bearer", "role": role,
                "expires_in": settings.jwt_expire_minutes * 60, "user": {"username": body.username, "role": role}}

    @app.get(f"{API_PREFIX}/models", tags=["models"])
    def list_models(service: ModelService = Depends(get_model_service), settings: Settings = Depends(get_settings_dep),
                    _=Depends(require_role("engineer"))):
        summary_path = settings.models_dir / "training_summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        return {"default": service.default_model, "available": service.available(), "loaded": service.loaded(),
                "best_by_validation": summary.get("best_model_by_val_rmse"), "rul_cap": summary.get("rul_cap"),
                "required_cycles": {name: required_rows(name) for name in MODEL_FILES}}

    @app.post(f"{API_PREFIX}/machines", status_code=201, tags=["machines"])
    def create_machine(body: MachineCreate, session=Depends(get_session), _=Depends(require_role("admin"))):
        machine_id = body.machine_id or f"M-{uuid4().hex[:8]}"
        if session.get(Machine, machine_id) is not None:
            raise ApiError("MACHINE_EXISTS", f"machine {machine_id} already exists", 409)
        session.add(Machine(id=machine_id, name=body.name))
        session.commit()
        return {"machine_id": machine_id, "name": body.name, "status": "running"}

    @app.get(f"{API_PREFIX}/machines", tags=["machines"])
    def list_machines(status: str | None = None, pg=Depends(ops.page_params), session=Depends(get_session), _=Depends(require_role("operator"))):
        page, size = pg
        stmt = select(Machine).order_by(Machine.id)
        if status:
            stmt = stmt.where(Machine.status == status)
        rows = session.execute(stmt).scalars().all()
        items = [ops.machine_item(session, m) for m in rows[(page - 1) * size: page * size]]
        return ops.paged(items, len(rows), page, size)

    def _require_machine(session, machine_id):
        return ops.require_machine(session, machine_id)

    @app.post(f"{API_PREFIX}/machines/{{machine_id}}/sensor-logs", status_code=201, tags=["sensor-logs"])
    def ingest_sensor_logs(machine_id: str, body: dict = Body(...), session=Depends(get_session),
                           service: ModelService = Depends(get_model_service), _=Depends(require_role("engineer"))):
        _require_machine(session, machine_id)
        readings = body.get("readings")
        rows = validate_readings(readings, service.artifacts)
        logs = [SensorLog(machine_id=machine_id, timestamp=ts, sensor_type=sensor, value=value) for ts, sensor, value in rows]
        try:
            session.add_all(logs)
            session.flush()
            session.commit()
        except IntegrityError:
            session.rollback()
            raise ApiError("VALIDATION_ERROR", "duplicate (machine, timestamp, sensor_type) already stored", 422)
        ids = [log_row.id for log_row in logs]
        return {"inserted": len(logs), "first_log_id": min(ids), "last_log_id": max(ids)}

    @app.get(f"{API_PREFIX}/machines/{{machine_id}}/sensor-logs", tags=["sensor-logs"])
    def list_sensor_logs(machine_id: str, sensor_type: str | None = None, pg=Depends(ops.page_params),
                         session=Depends(get_session), _=Depends(require_role("operator"))):
        _require_machine(session, machine_id)
        page, size = pg
        stmt = select(SensorLog).where(SensorLog.machine_id == machine_id)
        if sensor_type:
            stmt = stmt.where(SensorLog.sensor_type == sensor_type)
        stmt = stmt.order_by(SensorLog.timestamp.desc(), SensorLog.id.desc())
        total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        rows = session.execute(stmt.offset((page - 1) * size).limit(size)).scalars().all()
        items = [{"timestamp": as_utc(r.timestamp).isoformat(), "sensor_type": r.sensor_type, "value": r.value} for r in rows]
        return ops.paged(items, total, page, size)

    @app.post(f"{API_PREFIX}/machines/{{machine_id}}/predictions", tags=["predictions"])
    def predict(machine_id: str, body: dict | None = Body(default=None), model: str | None = Query(None),
                window_size: int | None = Query(None, ge=1, le=MAX_WINDOW), session=Depends(get_session),
                service: ModelService = Depends(get_model_service), settings: Settings = Depends(get_settings_dep),
                _=Depends(require_role("engineer"))):
        machine = _require_machine(session, machine_id)
        body = body or {}
        window_size = window_size or body.get("window_size")
        name = model or service.default_model
        if name not in MODEL_FILES:
            raise ApiError("VALIDATION_ERROR", f"unknown model {name!r}; choose one of {sorted(MODEL_FILES)}", 422)
        window = int(window_size) if window_size else required_rows(name)
        frame = ops.window_frame(session, service, machine_id, window)
        # Fewer rows than requested = the frame is the machine's whole history (a short engine).
        result = service.predict(frame, name, full_history=len(frame) < window)
        anomaly_score = result.get("anomaly_score")
        info = ops.assess(session, machine_id, result["rul_mean"], result["rul_std"], anomaly_score=anomaly_score)
        record = Prediction(machine_id=machine_id, model_name=name, rul_mean=result["rul_mean"], rul_lower=result["rul_lower"],
                            rul_upper=result["rul_upper"], rul_std=result["rul_std"], anomaly_score=anomaly_score,
                            window_size=window, latency_ms=result["latency_ms"],
                            failure_probability=info["failure_probability"], severity=info["severity"])
        session.add(record)
        session.flush()
        alert = ops.raise_alert_if_needed(session, machine, record, info["previous_severity"])  # same transaction
        session.commit()
        tracking.log_prediction(settings, name, window, result, result["latency_ms"])
        return {**ops.prediction_dict(record), **result, "window_size": window,
                "alert": ops.alert_dict(alert) if alert else None}

    @app.get(f"{API_PREFIX}/machines/{{machine_id}}/predictions", tags=["predictions"])
    def prediction_history(machine_id: str, pg=Depends(ops.page_params), session=Depends(get_session), _=Depends(require_role("operator"))):
        _require_machine(session, machine_id)
        page, size = pg
        stmt = select(Prediction).where(Prediction.machine_id == machine_id).order_by(Prediction.id.desc())
        total = session.execute(select(func.count()).select_from(stmt.subquery())).scalar_one()
        rows = session.execute(stmt.offset((page - 1) * size).limit(size)).scalars().all()
        return ops.paged([ops.prediction_dict(p) for p in rows], total, page, size)

    ops.register(app, API_PREFIX)
    return app


app = create_app()