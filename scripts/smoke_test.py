"""Simple smoke test for a running Aura backend.

Usage:
    python scripts/smoke_test.py --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request


def post_json(url: str, payload: dict) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    print("==> GET /health")
    health = get_json(base + "/health")
    print(json.dumps(health, indent=2))

    print("\n==> POST /api/v1/chat")
    body = {
        "session_id": "smoke-session-1",
        "messages": [{"role": "user", "content": "Hello! In one sentence, what is Aura?"}],
        "max_new_tokens": 128,
        "temperature": 0.7,
    }
    resp = post_json(base + "/api/v1/chat", body)
    print(json.dumps(resp, indent=2))

    print("\n==> POST /api/v1/chat (follow-up, same session)")
    body2 = {
        "session_id": "smoke-session-1",
        "messages": [{"role": "user", "content": "What did I just ask you?"}],
        "max_new_tokens": 128,
    }
    resp2 = post_json(base + "/api/v1/chat", body2)
    print(json.dumps(resp2, indent=2))

    print("\nSmoke test OK.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
