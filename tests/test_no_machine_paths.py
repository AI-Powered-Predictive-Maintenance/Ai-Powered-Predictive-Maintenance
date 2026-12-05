"""Guards the cleanup: no Windows paths, no duplicate modules."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOWS_PATH = re.compile(r"[A-Za-z]:\\\\|[A-Za-z]:\\Users|r\"\.\.\\|\.\.\\\\results")
SKIP_DIRS = {"__pycache__", ".venv", "venv", ".git", "site-packages"}


def python_files():
    return [
        p for p in ROOT.rglob("*.py")
        if not any(part in SKIP_DIRS for part in p.parts) and p.parts[-2] != "tests"
    ]


def test_no_windows_paths_in_code():
    offenders = [
        str(p.relative_to(ROOT))
        for p in python_files()
        if WINDOWS_PATH.search(p.read_text(encoding="utf-8", errors="ignore"))
    ]
    assert offenders == []


def test_no_duplicate_copies():
    assert not (ROOT / "rul.py").exists()
    assert not (ROOT / "explainability" / "reference").exists()
    assert not (ROOT / "explainability" / "models").exists()
    assert not (ROOT / "anomaly_detection" / "train_autoencoder_old.py").exists()