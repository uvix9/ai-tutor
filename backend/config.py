import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", str(ROOT / "data")))
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large:latest")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"
TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.611"))
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.50"))
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", "140"))
OVERLAP_WORDS = int(os.getenv("OVERLAP_WORDS", "30"))


def model_key():
    return f"{'fake' if FAKE_MODELS else 'ollama'}:{EMBED_MODEL}"
