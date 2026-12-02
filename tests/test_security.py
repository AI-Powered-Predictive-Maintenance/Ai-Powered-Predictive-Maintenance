"""NFR-SEC-01: password hashing (TC-18, backend side)."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.security import hash_password, verify_password  # noqa: E402


def test_hash_is_salted_and_verifies():
    first, second = hash_password("correct horse", 1000), hash_password("correct horse", 1000)
    assert first != second                      # random salt
    assert verify_password("correct horse", first)
    assert not verify_password("wrong password", first)


def test_plain_password_is_never_in_the_hash():
    assert "correct horse" not in hash_password("correct horse", 1000)


def test_short_password_is_rejected():
    with pytest.raises(ValueError):
        hash_password("short")


def test_malformed_hash_does_not_crash():
    assert not verify_password("x", "not-a-hash")
    assert not verify_password("x", "md5$1$00$00")
