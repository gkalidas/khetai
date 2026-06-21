"""
Central configuration for the farming project.
All values read from environment variables; defaults suit a local dev setup.
Import this module everywhere instead of calling os.getenv() directly.

A .env file in the project root is loaded automatically (if python-dotenv is
installed), so config is honoured whether the server is launched via
deploy/start.sh or by running `uvicorn main:app` directly.
"""

import os
from pathlib import Path

# Load .env from the project root if present. Done here (not just in start.sh)
# so a direct `uvicorn main:app` launch picks up the same config. Optional dep:
# if python-dotenv is missing we silently fall back to process environment only.
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

OLLAMA_URL   = os.getenv("OLLAMA_URL",   "http://localhost:11434")  # Ollama API base URL
VISION_MODEL = os.getenv("VISION_MODEL", "llama3.2-vision:11b")     # LLaVA-style model used as fallback when ONNX is absent
TEXT_MODEL   = os.getenv("TEXT_MODEL",   "llama3:latest")           # Text LLM for advisory synthesis
DB_PATH      = os.getenv("FARMING_DB",   "farming.db")              # SQLite database file path
UPLOAD_DIR   = os.getenv("UPLOAD_DIR",   "uploads")                 # Directory for incoming photo uploads
MODELS_DIR   = os.getenv("MODELS_DIR",   "models")                  # Directory containing .onnx model files
PORT         = int(os.getenv("PORT",     "5002"))                    # FastAPI server port

# LLM request timeouts (seconds). Cold-start model loads on low-end CPUs (e.g. i3)
# can take minutes, so these are generous and overridable via env.
TEXT_TIMEOUT   = float(os.getenv("TEXT_TIMEOUT",   "300"))  # text advisory synthesis
VISION_TIMEOUT = float(os.getenv("VISION_TIMEOUT", "300"))  # vision LLM fallback
