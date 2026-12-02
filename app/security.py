"""Password hashing for the USERS table (NFR-SEC-01). Standard library only.

PBKDF2-HMAC-SHA256 with a random salt and a high iteration count. Stage 4 mentions bcrypt;
PBKDF2 gives the same salted, slow-hash guarantee without a native dependency (documented
deviation). Hash format: pbkdf2_sha256$<iterations>$<salt hex>$<hash hex>.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets

ITERATIONS = 310_000
MIN_PASSWORD_LENGTH = 8


def hash_password(password: str, iterations: int = ITERATIONS) -> str:
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"password must have at least {MIN_PASSWORD_LENGTH} characters")
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations))
        return hmac.compare_digest(digest.hex(), digest_hex)
    except (ValueError, TypeError):
        return False
