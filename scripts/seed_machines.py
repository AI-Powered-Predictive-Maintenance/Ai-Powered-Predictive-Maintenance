import argparse
import json
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
MAPPING_PATH = ROOT / "data" / "machine_mapping.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description="Create one API machine per NASA test engine and write data/machine_mapping.json")
    parser.add_argument("--api-url", default=os.getenv("HEXAMIND_API_URL", "http://localhost:8000/api/v1"))
    parser.add_argument("--units", type=int, default=100)
    args = parser.parse_args(argv)
    username = os.getenv("ADMIN_USERNAME", "admin")
    password = os.getenv("ADMIN_PASSWORD")
    if not password:
        sys.exit("Set ADMIN_PASSWORD (same value as in .env)")
    base = args.api_url.rstrip("/")
    login = requests.post(f"{base}/auth/login", json={"username": username, "password": password}, timeout=15)
    login.raise_for_status()
    headers = {"Authorization": f"Bearer {login.json()['access_token']}"}
    mapping = {}
    for unit in range(1, args.units + 1):
        machine_id = f"engine-{unit:03d}"
        response = requests.post(f"{base}/machines", json={"machine_id": machine_id, "name": f"FD001 test engine {unit}"}, headers=headers, timeout=15)
        if response.status_code not in (201, 409):
            response.raise_for_status()
        mapping[str(unit)] = machine_id
    MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
    MAPPING_PATH.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    print(f"{len(mapping)} machines ready, mapping written to {MAPPING_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
