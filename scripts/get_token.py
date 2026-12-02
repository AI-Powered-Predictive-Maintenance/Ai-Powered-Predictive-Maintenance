import argparse
import os
import sys

import requests


def main(argv=None):
    parser = argparse.ArgumentParser(description="Print a JWT for the replay client (export it as HEXAMIND_API_TOKEN)")
    parser.add_argument("--api-url", default=os.getenv("HEXAMIND_API_URL", "http://localhost:8000/api/v1"))
    parser.add_argument("--role", choices=["engineer", "admin"], default="engineer")
    args = parser.parse_args(argv)
    prefix = args.role.upper()
    username = os.getenv(f"{prefix}_USERNAME", args.role)
    password = os.getenv(f"{prefix}_PASSWORD")
    if not password:
        sys.exit(f"Set {prefix}_PASSWORD (same value as in .env)")
    response = requests.post(f"{args.api_url.rstrip('/')}/auth/login", json={"username": username, "password": password}, timeout=15)
    response.raise_for_status()
    print(response.json()["access_token"])


if __name__ == "__main__":
    main()
