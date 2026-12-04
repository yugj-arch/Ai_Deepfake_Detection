"""Vercel ASGI entry point for the dashboard and prediction API."""

import os

# Serverless instances have a read-only application directory.
if os.getenv("VERCEL"):
    os.environ.setdefault("HF_HOME", "/tmp/huggingface")
    os.environ.setdefault("TORCH_HOME", "/tmp/torch")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

from backend.main import app  # noqa: E402, F401
