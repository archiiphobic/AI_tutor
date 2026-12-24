"""Environment-backed configuration for the AI Tutor backend."""

import os

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")

RETRIEVAL_K = int(os.getenv("RETRIEVAL_K", "3"))
TEXT_MIN_SIM = float(os.getenv("TEXT_MIN_SIM", "0.70"))
DIAGRAM_MIN_SIM = float(os.getenv("DIAGRAM_MIN_SIM", "0.81"))

CHUNK_SIZE_WORDS = int(os.getenv("CHUNK_SIZE_WORDS", "140"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "25"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))

STORAGE_DIR = os.getenv("STORAGE_DIR", "data")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"
