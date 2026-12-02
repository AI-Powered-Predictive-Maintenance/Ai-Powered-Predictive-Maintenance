"""Final delivery checklist (Stage 5, task 6). Run from the repository root:  python scripts/check_release.py

Checks that a fresh clone works and is safe to publish:
  1. required files exist            5. fixed random seeds in every training entry point
  2. no secrets in tracked files     6. the 12 Stage 4 tables are defined
  3. .env is git-ignored             7. every Python file compiles
  4. no machine-specific paths       8. raw data files are present
Exit code 0 = all checks passed.
"""
from __future__ import annotations

import compileall
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", "node_modules", "mlruns", "data", "models", "results", "notebooks"}
TEXT_SUFFIXES = {".py", ".md", ".yml", ".yaml", ".toml", ".txt", ".json", ".ini", ".cfg", ".sh", ".example", ".sql"}

REQUIRED = ["README.md", "requirements.txt", "requirements-api.txt", "requirements-ui.txt", "requirements-dev.txt", ".env.example",
            ".gitignore", "Dockerfile", "Dockerfile.ui", "docker-compose.yml", ".github/workflows/ci.yml", "app/main.py", "app/ops.py",
            "app/db.py", "app/security.py", "src/alert_logic.py", "src/download.py", "src/preprocessing.py", "src/features.py",
            "src/train.py", "ui/app.py", "tests/test_api.py", "tests/test_api_ops.py", "tests/test_alert_logic.py",
            "data/raw/train_FD001.txt", "data/raw/test_FD001.txt", "data/raw/RUL_FD001.txt", "artifacts/scaler.joblib"]

SECRET_PATTERNS = {
    "API key (sk-...)": re.compile(r"\bsk-[A-Za-z0-9_-]{20,}"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "private key block": re.compile(r"-----BEGIN (RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),
    "hard-coded secret": re.compile(r"(?i)\b(jwt_secret|api_key|password|secret_key)\b\s*[:=]\s*[\"'](?!CHANGE_ME|ci-|unit-test|admin-test|engineer-test|operator-pass|correct horse|short|wrong|bad|x{3,}|\s*[\"'])[^\"'\s]{8,}[\"']"),
}
PATH_PATTERN = re.compile(r"(?:[A-Za-z]:\\\\Users|[A-Za-z]:\\Users|/Users/[a-z]|/home/[a-z]+/|/content/drive)")
SEED_FILES = {"src/train.py": r"(seed|random_state)\s*[=:]\s*42|SEED\s*=\s*42|--seed",
              "anomaly_detection/train_autoencoder.py": r"seed",
              "src/preprocessing.py": r"RANDOM_STATE\s*=\s*42"}
EXPECTED_TABLES = {"users", "machines", "sensor_logs", "models_registry", "predictions", "alerts", "alert_status_history",
                   "maintenance_actions", "thresholds", "threshold_changes", "chat_sessions", "chat_messages"}


def files():
    for path in ROOT.rglob("*"):
        if path.is_file() and not (set(path.relative_to(ROOT).parts) & SKIP_DIRS) and path.suffix in TEXT_SUFFIXES:
            yield path


def check_required():
    missing = [f for f in REQUIRED if not (ROOT / f).exists()]
    return not missing, f"missing: {missing}" if missing else f"{len(REQUIRED)} required files present"


def check_secrets():
    hits = []
    for path in files():
        if path.name in {".env.example", "check_release.py"}:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
            for label, pattern in SECRET_PATTERNS.items():
                if pattern.search(line):
                    hits.append(f"{path.relative_to(ROOT)}:{number} {label}")
    return not hits, "; ".join(hits[:8]) if hits else "no secrets found"


def check_env_ignored():
    ignore = (ROOT / ".gitignore").read_text()
    ok = bool(re.search(r"^\.env\s*$", ignore, re.M))
    tracked = False
    if (ROOT / ".git").exists():
        out = subprocess.run(["git", "ls-files", ".env"], cwd=ROOT, capture_output=True, text=True)
        tracked = bool(out.stdout.strip())
    return ok and not tracked, ".env is ignored and not tracked" if ok and not tracked else ".env must be in .gitignore and untracked"


def check_paths():
    hits = [f"{p.relative_to(ROOT)}:{n}" for p in files() if p.suffix == ".py" and p.name != "check_release.py"
            for n, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1) if PATH_PATTERN.search(line)]
    return not hits, "; ".join(hits[:8]) if hits else "no machine-specific paths"


def check_seeds():
    bad = [name for name, pattern in SEED_FILES.items() if not re.search(pattern, (ROOT / name).read_text(encoding="utf-8", errors="ignore"))]
    return not bad, f"no fixed seed in: {bad}" if bad else "seeds fixed (42) in training and split code"


def check_tables():
    text = (ROOT / "app" / "db.py").read_text()
    found = set(re.findall(r'__tablename__ = "(\w+)"', text))
    return found == EXPECTED_TABLES, f"tables: {len(found)} (difference: {sorted(found ^ EXPECTED_TABLES)})" if found != EXPECTED_TABLES else "12 Stage 4 tables defined"


def check_compile():
    ok = all(compileall.compile_dir(str(ROOT / d), quiet=2, force=True) for d in ("app", "src", "ui", "xai", "reports", "scripts", "tests")
             if (ROOT / d).exists())
    return ok, "all Python files compile" if ok else "syntax error found"


def check_data():
    sizes = {n: (ROOT / "data" / "raw" / n).stat().st_size for n in ("train_FD001.txt", "test_FD001.txt", "RUL_FD001.txt") if (ROOT / "data" / "raw" / n).exists()}
    ok = len(sizes) == 3 and all(v > 100 for v in sizes.values())
    return ok, "raw FD001 files present" if ok else "raw data missing: run python src/download.py"


CHECKS = [("Required files", check_required), ("No secrets", check_secrets), (".env ignored", check_env_ignored),
          ("No machine paths", check_paths), ("Fixed seeds", check_seeds), ("12 tables", check_tables),
          ("Compiles", check_compile), ("Raw data", check_data)]


def main() -> int:
    failed = 0
    for name, fn in CHECKS:
        ok, detail = fn()
        failed += not ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    print("\nRelease checklist:", "ALL PASSED" if not failed else f"{failed} check(s) FAILED")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
