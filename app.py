# app.py — Hugging Face Spaces entry point
# HF Spaces looks for app.py at the root level.
# This file starts both the backend and the Gradio UI together.

import subprocess
import sys
import time
import os
from pathlib import Path

# Start FastAPI backend in background
backend = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "backend.api.main:app",
     "--host", "0.0.0.0", "--port", "8000"],
    cwd=Path(__file__).parent,
)

time.sleep(5)
print("Backend started.")

# Launch Gradio UI (HF Spaces expects this to block)
exec(open("frontend/app.py").read())
