import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _int(name, default):
    return int(os.getenv(name, default))


@dataclass
class Settings:
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'hexamind.db'}"))
    jwt_secret: str = field(default_factory=lambda: os.getenv("JWT_SECRET") or secrets.token_urlsafe(32))
    jwt_expire_minutes: int = field(default_factory=lambda: _int("JWT_EXPIRE_MINUTES", 60))
    auth_enabled: bool = field(default_factory=lambda: os.getenv("AUTH_ENABLED", "true").lower() != "false")
    admin_username: str = field(default_factory=lambda: os.getenv("ADMIN_USERNAME", "admin"))
    admin_password: str = field(default_factory=lambda: os.getenv("ADMIN_PASSWORD", ""))
    engineer_username: str = field(default_factory=lambda: os.getenv("ENGINEER_USERNAME", "engineer"))
    engineer_password: str = field(default_factory=lambda: os.getenv("ENGINEER_PASSWORD", ""))
    default_model: str = field(default_factory=lambda: os.getenv("DEFAULT_MODEL", "gru"))
    models_dir: Path = field(default_factory=lambda: Path(os.getenv("RUL_MODELS_DIR", PROJECT_ROOT / "models")))
    artifacts_dir: Path = field(default_factory=lambda: Path(os.getenv("ARTIFACTS_DIR", PROJECT_ROOT / "artifacts")))
    mlflow_tracking_uri: str = field(default_factory=lambda: os.getenv("MLFLOW_TRACKING_URI", ""))
    mlflow_experiment: str = field(default_factory=lambda: os.getenv("MLFLOW_EXPERIMENT_NAME", "hexamind-rul"))
    log_predictions_to_mlflow: bool = field(default_factory=lambda: os.getenv("MLFLOW_LOG_PREDICTIONS", "false").lower() == "true")


def get_settings() -> Settings:
    return Settings()
