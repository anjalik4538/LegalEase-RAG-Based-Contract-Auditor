"""
run.py
One-click launcher for LegalEase.
Starts both the FastAPI backend and Gradio frontend.

Usage:
    python run.py
"""

import subprocess
import sys
import time
import os
import signal
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

ROOT = Path(__file__).parent

def check_env():
    key = os.getenv("GROQ_API_KEY", "")
    if not key or key == "your_groq_api_key_here":
        print("\n" + "="*55)
        print("  GROQ_API_KEY not set!")
        print("  1. Copy .env.example to .env")
        print("  2. Get free key at: https://console.groq.com")
        print("  3. Paste key in .env file")
        print("="*55 + "\n")
        sys.exit(1)

def start_backend():
    print("Starting FastAPI backend on http://localhost:8000 ...")
    return subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "backend.api.main:app",
         "--host", "0.0.0.0", "--port", "8000", "--reload"],
        cwd=ROOT,
    )

def start_frontend():
    print("Starting Gradio UI on http://localhost:7860 ...")
    return subprocess.Popen(
        [sys.executable, "frontend/app.py"],
        cwd=ROOT,
    )

def main():
    print("\n" + "="*55)
    print("  ⚖️  LegalEase — RAG Contract Auditor")
    print("="*55)

    check_env()

    backend = start_backend()
    time.sleep(3)

    frontend = start_frontend()

    print("\n✅ LegalEase is running!")
    print("   Backend API:  http://localhost:8000")
    print("   API Docs:     http://localhost:8000/docs")
    print("   Gradio UI:    http://localhost:7860")
    print("\nPress Ctrl+C to stop.\n")

    try:
        backend.wait()
    except KeyboardInterrupt:
        print("\nShutting down...")
        backend.terminate()
        frontend.terminate()
        sys.exit(0)

if __name__ == "__main__":
    main()
