"""Centralized configuration for the local free stack."""

import os
from dotenv import load_dotenv

load_dotenv()

# ── Local store & free model settings ─────────────────────
DEFAULT_NAMESPACE = "main"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
LLM_MODEL = os.getenv("LLM_MODEL", "google/flan-t5-small")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "256"))
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "compound-beta-mini")
GROQ_EMBEDDING_MODEL = os.getenv("GROQ_EMBEDDING_MODEL", "text-embedding-3-small")
USE_GROQ = bool(GROQ_API_KEY)
USE_GROQ_EMBEDDINGS = bool(GROQ_API_KEY and GROQ_EMBEDDING_MODEL)
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "chroma")
CHUNK_SIZE = 250
CHUNK_OVERLAP = 50
TIKTOKEN_MODEL = "gpt-3.5-turbo-0125"

# ── Data ─────────────────────────────────────────────────
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
CSV_PATH = os.path.join(DATA_DIR, "tedx.csv")
