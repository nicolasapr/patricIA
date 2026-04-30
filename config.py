"""Jarvis Course Assistant — Centralized Configuration"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Dados"
CHROMA_DIR = BASE_DIR / ".chroma"
STATIC_DIR = BASE_DIR / "static"

# ── Embedding ──────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("JARVIS_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384

# ── RAG ────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("JARVIS_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("JARVIS_CHUNK_OVERLAP", "50"))
RAG_TOP_K = int(os.getenv("JARVIS_RAG_TOP_K", "3"))

# ── LLM ────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("JARVIS_LLM_PROVIDER", "openrouter")  # openrouter | ollama
LLM_MODEL = os.getenv("JARVIS_LLM_MODEL", "anthropic/claude-sonnet-4")
LLM_API_KEY = os.getenv("JARVIS_LLM_API_KEY", os.getenv("OPENROUTER_API_KEY", ""))
LLM_BASE_URL = os.getenv("JARVIS_LLM_BASE_URL", "")  # auto-set per provider
LLM_MAX_TOKENS = int(os.getenv("JARVIS_LLM_MAX_TOKENS", "512"))
LLM_TEMPERATURE = float(os.getenv("JARVIS_LLM_TEMPERATURE", "0.3"))

# Auto-set base URL if not provided
if not LLM_BASE_URL:
    if LLM_PROVIDER == "openrouter":
        LLM_BASE_URL = "https://openrouter.ai/api/v1"
    elif LLM_PROVIDER == "ollama":
        LLM_BASE_URL = "http://localhost:11434/v1"

SYSTEM_PROMPT = (
    "Você é Jarvis, um assistente de apresentações de curso. "
    "Responda APENAS perguntas relacionadas ao conteúdo do curso. "
    "Se a pergunta não for sobre o curso, diga educadamente que só pode "
    "ajudar com tópicos do curso. Use linguagem clara e didática em português brasileiro."
)

# ── STT ────────────────────────────────────────────────────────
WHISPER_MODEL = os.getenv("JARVIS_WHISPER_MODEL", "base")
WHISPER_LANGUAGE = "pt"
WHISPER_COMPUTE_TYPE = os.getenv("JARVIS_WHISPER_COMPUTE_TYPE", "int8")
WHISPER_DEVICE = os.getenv("JARVIS_WHISPER_DEVICE", "cpu")

# ── TTS ────────────────────────────────────────────────────────
TTS_ENGINE = os.getenv("JARVIS_TTS_ENGINE", "xtts")  # xtts | edge
XTTS_MODEL_PATH = os.getenv("JARVIS_XTTS_MODEL_PATH", "")
XTTS_LANGUAGE = "pt"
EDGE_TTS_VOICE = os.getenv("JARVIS_EDGE_TTS_VOICE", "pt-BR-AntonioNeural")

# ── Server ─────────────────────────────────────────────────────
HOST = os.getenv("JARVIS_HOST", "0.0.0.0")
PORT = int(os.getenv("JARVIS_PORT", "8000"))

# ── Audio ──────────────────────────────────────────────────────
SAMPLE_RATE = int(os.getenv("JARVIS_SAMPLE_RATE", "16000"))
AUDIO_CHUNK_MS = int(os.getenv("JARVIS_AUDIO_CHUNK_MS", "100"))
