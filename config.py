"""patricIA Course Assistant — Centralized Configuration"""

import os
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "Dados"
CHROMA_DIR = Path(os.getenv("PATRICIA_CHROMA_DIR", str(BASE_DIR / ".chroma")))
STATIC_DIR = BASE_DIR / "static"

# ── Embedding ──────────────────────────────────────────────────
EMBEDDING_MODEL = os.getenv("PATRICIA_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
EMBEDDING_DIMENSION = 384

# ── RAG ────────────────────────────────────────────────────────
CHUNK_SIZE = int(os.getenv("PATRICIA_CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("PATRICIA_CHUNK_OVERLAP", "50"))
RAG_TOP_K = int(os.getenv("PATRICIA_RAG_TOP_K", "3"))

# ── LLM ────────────────────────────────────────────────────────
LLM_PROVIDER = os.getenv("PATRICIA_LLM_PROVIDER", "openrouter")  # openrouter | ollama
LLM_MODEL = os.getenv("PATRICIA_LLM_MODEL")
if not LLM_MODEL:
    if LLM_PROVIDER == "openrouter":
        LLM_MODEL = "nvidia/llama-3.1-nemotron-70b-instruct"
    else:
        LLM_MODEL = "llama3"
LLM_API_KEY = os.getenv(
    "PATRICIA_LLM_API_KEY",
    os.getenv("OPENROUTER_API_KEY", ""),
)
LLM_BASE_URL = os.getenv("PATRICIA_LLM_BASE_URL", "")  # auto-set per provider
LLM_MAX_TOKENS = int(os.getenv("PATRICIA_LLM_MAX_TOKENS", "512"))
LLM_TEMPERATURE = float(os.getenv("PATRICIA_LLM_TEMPERATURE", "0.3"))

# Auto-set base URL if not provided
if not LLM_BASE_URL:
    if LLM_PROVIDER == "openrouter":
        LLM_BASE_URL = "https://openrouter.ai/api/v1"
    elif LLM_PROVIDER == "ollama":
        LLM_BASE_URL = "http://localhost:11434/v1"

SYSTEM_PROMPT = (
    "Você é patricIA, um assistente de apresentações de curso. "
    "Responda APENAS perguntas relacionadas ao conteúdo do curso. "
    "Se a pergunta não for sobre o curso, diga educadamente que só pode "
    "ajudar com tópicos do curso. Use linguagem clara e didática "
    "em português brasileiro."
)

# ── STT ────────────────────────────────────────────────────────
WHISPER_MODEL = os.getenv("PATRICIA_WHISPER_MODEL", "base")
WHISPER_LANGUAGE = "pt"
WHISPER_COMPUTE_TYPE = os.getenv("PATRICIA_WHISPER_COMPUTE_TYPE", "int8")
WHISPER_DEVICE = os.getenv("PATRICIA_WHISPER_DEVICE", "cpu")

# ── TTS ────────────────────────────────────────────────────────
TTS_ENGINE = os.getenv("PATRICIA_TTS_ENGINE", "xtts")  # xtts | edge
XTTS_MODEL_PATH = os.getenv("PATRICIA_XTTS_MODEL_PATH", "")
XTTS_LANGUAGE = "pt"
# FranciscaNeural usually sounds more natural for PT-BR but Antonio is also good.
EDGE_TTS_VOICE = os.getenv("PATRICIA_EDGE_TTS_VOICE", "pt-BR-FranciscaNeural")

# ── Server ─────────────────────────────────────────────────────
HOST = os.getenv("PATRICIA_HOST", "0.0.0.0")
PORT = int(os.getenv("PATRICIA_PORT", "8000"))

# ── Audio ──────────────────────────────────────────────────────
SAMPLE_RATE = int(os.getenv("PATRICIA_SAMPLE_RATE", "16000"))
AUDIO_CHUNK_MS = int(os.getenv("PATRICIA_AUDIO_CHUNK_MS", "100"))
