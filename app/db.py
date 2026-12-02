from datetime import datetime, timezone

from sqlalchemy import (Boolean, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, Text, UniqueConstraint,
                        create_engine, select)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker


def utcnow():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Machine(Base):
    __tablename__ = "machines"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), default="")
    status: Mapped[str] = mapped_column(String(16), default="running")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)  # = installed_at in Stage 4


class SensorLog(Base):
    __tablename__ = "sensor_logs"
    __table_args__ = (
        UniqueConstraint("machine_id", "timestamp", "sensor_type", name="uq_machine_ts_sensor"),
        Index("ix_sensor_logs_machine_ts", "machine_id", "timestamp"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(64), ForeignKey("machines.id"))
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    sensor_type: Mapped[str] = mapped_column(String(32))
    value: Mapped[float] = mapped_column(Float)


class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(64), ForeignKey("machines.id"), index=True)
    model_name: Mapped[str] = mapped_column(String(32))
    rul_mean: Mapped[float] = mapped_column(Float)
    rul_lower: Mapped[float] = mapped_column(Float)
    rul_upper: Mapped[float] = mapped_column(Float)
    rul_std: Mapped[float] = mapped_column(Float)
    window_size: Mapped[int] = mapped_column(Integer)
    latency_ms: Mapped[float] = mapped_column(Float)
    failure_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(16), default="normal")
    explanation_ref: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


# ---------------------------------------------------------------------------
# Stage 4 tables added in Task 6 (12 tables in total): users, models_registry, alerts,
# alert_status_history, maintenance_actions, thresholds, threshold_changes, chat_sessions,
# chat_messages. Enumerations are enforced with CHECK constraints so the same code runs
# on PostgreSQL (production) and SQLite (tests).
# ---------------------------------------------------------------------------
class User(Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("role in ('admin','engineer','operator')", name="ck_users_role"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50), unique=True)
    email: Mapped[str] = mapped_column(String(255), unique=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(16))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelRegistry(Base):
    __tablename__ = "models_registry"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), unique=True)
    version: Mapped[str] = mapped_column(String(32), default="1.0.0")
    is_active: Mapped[bool] = mapped_column(Boolean, default=False)


class Threshold(Base):
    __tablename__ = "thresholds"
    __table_args__ = (CheckConstraint("metric in ('rul','failure_probability','anomaly_score')", name="ck_threshold_metric"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("machines.id"), nullable=True)  # NULL = global
    sensor_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    metric: Mapped[str] = mapped_column(String(32))
    warning_value: Mapped[float] = mapped_column(Float)
    critical_value: Mapped[float] = mapped_column(Float)
    updated_by: Mapped[str | None] = mapped_column(String(50), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ThresholdChange(Base):
    __tablename__ = "threshold_changes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    threshold_id: Mapped[int] = mapped_column(Integer, ForeignKey("thresholds.id"))
    changed_by: Mapped[str] = mapped_column(String(50))
    old_warning: Mapped[float] = mapped_column(Float)
    new_warning: Mapped[float] = mapped_column(Float)
    old_critical: Mapped[float] = mapped_column(Float)
    new_critical: Mapped[float] = mapped_column(Float)
    reason: Mapped[str | None] = mapped_column(Text, nullable=True)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Alert(Base):
    __tablename__ = "alerts"
    __table_args__ = (
        CheckConstraint("severity in ('warning','critical')", name="ck_alert_severity"),
        CheckConstraint("status in ('new','acknowledged','escalated','closed')", name="ck_alert_status"),
        Index("ix_alerts_machine_created", "machine_id", "created_at"),
    )
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    machine_id: Mapped[str] = mapped_column(String(64), ForeignKey("machines.id"))
    prediction_id: Mapped[int] = mapped_column(Integer, ForeignKey("predictions.id"))
    severity: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(16), default="new")   # current status (history is the audit trail)
    message: Mapped[str] = mapped_column(Text)
    acknowledged_by: Mapped[str | None] = mapped_column(String(50), nullable=True)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class AlertStatusHistory(Base):
    __tablename__ = "alert_status_history"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[int] = mapped_column(Integer, ForeignKey("alerts.id"), index=True)
    status: Mapped[str] = mapped_column(String(16))
    changed_by: Mapped[str | None] = mapped_column(String(50), nullable=True)   # NULL for the automatic 'new'
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    changed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class MaintenanceAction(Base):
    __tablename__ = "maintenance_actions"
    __table_args__ = (CheckConstraint("action_type in ('inspection','repair','replacement','false_alarm')",
                                      name="ck_action_type"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_id: Mapped[int] = mapped_column(Integer, ForeignKey("alerts.id"))
    machine_id: Mapped[str] = mapped_column(String(64), ForeignKey("machines.id"))
    technician: Mapped[str] = mapped_column(String(50))
    action_type: Mapped[str] = mapped_column(String(16))
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    performed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ChatSession(Base):
    __tablename__ = "chat_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(50))
    machine_id: Mapped[str | None] = mapped_column(String(64), ForeignKey("machines.id"), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ChatMessage(Base):
    __tablename__ = "chat_messages"
    __table_args__ = (CheckConstraint("sender in ('user','assistant')", name="ck_chat_sender"),
                      Index("ix_chat_messages_session_sent", "session_id", "sent_at"))
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[int] = mapped_column(Integer, ForeignKey("chat_sessions.id", ondelete="CASCADE"))
    sender: Mapped[str] = mapped_column(String(16))
    content: Mapped[str] = mapped_column(Text)
    sent_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


def make_engine(url):
    kwargs = {"future": True, "pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    return create_engine(url, **kwargs)


def make_session_factory(engine):
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db(engine):
    Base.metadata.create_all(engine)


def seed_defaults(session_factory, model_names, default_model, thresholds):
    """Idempotent: global thresholds and the model registry rows are created once."""
    with session_factory() as session:
        if session.execute(select(Threshold.id).limit(1)).first() is None:
            for t in thresholds:
                session.add(Threshold(metric=t["metric"], warning_value=t["warning_value"], critical_value=t["critical_value"]))
        known = set(session.execute(select(ModelRegistry.model_name)).scalars())
        for name in model_names:
            if name not in known:
                session.add(ModelRegistry(model_name=name, is_active=(name == default_model)))
        session.commit()


def as_utc(value):
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def latest_timestamps(session, machine_id, limit):
    stmt = (
        select(SensorLog.timestamp)
        .where(SensorLog.machine_id == machine_id)
        .distinct()
        .order_by(SensorLog.timestamp.desc())
        .limit(limit)
    )
    return [as_utc(ts) for ts in session.execute(stmt).scalars().all()]
