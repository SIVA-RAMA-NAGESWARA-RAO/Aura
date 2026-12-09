"""
Vercel serverless entrypoint for the Aura backend.

This runs the Aura FastAPI app in DEMO_MODE on Vercel so the public demo link
works without a GPU. The full inference code (Qwen2.5-1.5B-Instruct + 4-bit
quantization) lives in backend/app/ and is used when deployed on a GPU machine.
"""

import os
import sys

# Force demo mode on Vercel (no GPU / no heavy model deps in serverless).
os.environ.setdefault("AURA_DEMO_MODE", "true")
os.environ.setdefault("CORS_ORIGINS", "*")

# Ensure the project root is importable so `backend.app` resolves.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.app.main import app  # noqa: E402

# Vercel Python runtime looks for `app` (ASGI) or `handler`.
__all__ = ["app"]
