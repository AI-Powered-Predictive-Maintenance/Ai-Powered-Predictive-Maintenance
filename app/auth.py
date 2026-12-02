import hmac
from datetime import datetime, timedelta, timezone

import jwt
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from .errors import ApiError

ROLE_ORDER = {"operator": 0, "engineer": 1, "admin": 2}
bearer = HTTPBearer(auto_error=False)


class LoginLimiter:
    """At most `limit` failed logins per username and client in `window` seconds (429 RATE_LIMITED)."""

    def __init__(self, limit=5, window=60):
        self.limit, self.window, self.failures = limit, window, {}

    def _recent(self, key, now):
        recent = [t for t in self.failures.get(key, []) if now - t < self.window]
        self.failures[key] = recent
        return recent

    def blocked(self, key, now):
        return len(self._recent(key, now)) >= self.limit

    def record_failure(self, key, now):
        self._recent(key, now).append(now)

    def reset(self, key):
        self.failures.pop(key, None)


def verify_credentials(settings, username, password, session=None):
    """Role of the user, or None. Database users first, then the two bootstrap accounts from the environment."""
    if session is not None:
        from sqlalchemy import select

        from .db import User
        from .security import verify_password
        user = session.execute(select(User).where(User.username == username)).scalars().first()
        if user is not None:
            return user.role if verify_password(password, user.password_hash) else None
    candidates = (
        (settings.admin_username, settings.admin_password, "admin"),
        (settings.engineer_username, settings.engineer_password, "engineer"),
    )
    for user, secret, role in candidates:
        if secret and hmac.compare_digest(username, user) and hmac.compare_digest(password, secret):
            return role
    return None


def create_token(settings, username, role):
    now = datetime.now(timezone.utc)
    payload = {"sub": username, "role": role, "iat": now, "exp": now + timedelta(minutes=settings.jwt_expire_minutes)}
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def require_role(minimum):
    from .deps import get_settings_dep

    def dependency(credentials: HTTPAuthorizationCredentials = Depends(bearer), settings=Depends(get_settings_dep)):
        if not settings.auth_enabled:
            return {"sub": "anonymous", "role": "admin"}
        if credentials is None:
            raise ApiError("UNAUTHENTICATED", "Bearer token required", 401)
        try:
            claims = jwt.decode(credentials.credentials, settings.jwt_secret, algorithms=["HS256"])
        except jwt.PyJWTError:
            raise ApiError("INVALID_TOKEN", "Invalid or expired token", 401)
        if ROLE_ORDER.get(claims.get("role"), -1) < ROLE_ORDER[minimum]:
            raise ApiError("FORBIDDEN", f"{minimum} role required", 403)
        return claims

    return dependency
