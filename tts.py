"""TTS Engine — Coqui XTTS v2 with edge-tts fallback"""

import asyncio
import io
import logging
import wave

import numpy as np

import config

logger = logging.getLogger(__name__)


class TTSEngine:
    """Text-to-speech engine: XTTS v2 (GPU) or edge-tts (cloud fallback)."""

    def __init__(self, engine: str | None = None):
        self.engine_name = engine or config.TTS_ENGINE
        self._xtts_model = None
        logger.info("TTS engine: %s", self.engine_name)

    def _load_xtts(self):
        """Lazily load Coqui XTTS v2 model."""
        if self._xtts_model is not None:
            return self._xtts_model

        try:
            from TTS.api import TTS as CoquiTTS
            logger.info("Loading XTTS v2 model: %s", config.XTTS_MODEL_PATH)
            self._xtts_model = CoquiTTS(config.XTTS_MODEL_PATH).to(
                "cuda" if _cuda_available() else "cpu")
            logger.info("XTTS v2 model loaded")
            return self._xtts_model
        except Exception as e:
            logger.warning("Failed to load XTTS v2: %s. Falling back to edge-tts.", e)
            self.engine_name = "edge"
            return None

    def synthesize(self, text: str) -> bytes:
        """Convert text to speech. Returns WAV audio bytes."""
        if not text.strip():
            return b""

        if self.engine_name == "xtts":
            return self._synthesize_xtts(text)
        else:
            return self._synthesize_edge(text)

    def _synthesize_xtts(self, text: str) -> bytes:
        """Synthesize with Coqui XTTS v2."""
        model = self._load_xtts()
        if model is None:
            return self._synthesize_edge(text)

        try:
            wav = model.tts(text=text, language=config.XTTS_LANGUAGE)
            return _numpy_to_wav(np.array(wav))
        except Exception as e:
            logger.error("XTTS synthesis error: %s. Falling back to edge-tts.", e)
            return self._synthesize_edge(text)

    def _synthesize_edge(self, text: str) -> bytes:
        """Synthesize with edge-tts (cloud, Microsoft voices)."""
        import edge_tts

        async def _run():
            communicate = edge_tts.Communicate(text, config.EDGE_TTS_VOICE)
            audio_chunks = []
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    audio_chunks.append(chunk["data"])
            return b"".join(audio_chunks)

        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If we're already in an async context, create a new loop
                import concurrent.futures
                with concurrent.futures.ThreadPoolExecutor() as pool:
                    mp3_data = pool.submit(asyncio.run, _run).result()
            else:
                mp3_data = loop.run_until_complete(_run())
        except RuntimeError:
            mp3_data = asyncio.run(_run())

        # edge-tts returns MP3; convert to WAV
        return _mp3_to_wav(mp3_data)

    def synthesize_chunks(self, text: str, chunk_size: int = 200) -> list[bytes]:
        """Synthesize text in chunks for streaming. Returns list of WAV chunks."""
        # Split text at sentence boundaries
        sentences = _split_sentences(text)
        chunks = []
        for sentence in sentences:
            if sentence.strip():
                wav = self.synthesize(sentence)
                if wav:
                    chunks.append(wav)
        return chunks


# ── Helpers ──────────────────────────────────────────────────────

def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def _numpy_to_wav(audio: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Convert numpy array to WAV bytes."""
    # Normalize to 16-bit PCM
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _mp3_to_wav(mp3_data: bytes) -> bytes:
    """Convert MP3 bytes to WAV bytes using ffmpeg."""
    import subprocess
    try:
        result = subprocess.run(["ffmpeg",
                                 "-i",
                                 "pipe:0",
                                 "-f",
                                 "wav",
                                 "-acodec",
                                 "pcm_s16le",
                                 "-ar",
                                 "24000",
                                 "-ac",
                                 "1",
                                 "pipe:1"],
                                input=mp3_data,
                                capture_output=True,
                                timeout=10,
                                )
        if result.returncode == 0:
            return result.stdout
    except Exception as e:
        logger.warning("ffmpeg conversion failed: %s", e)

    # Fallback: return raw MP3 if ffmpeg not available
    logger.warning("Returning raw MP3 (ffmpeg not available)")
    return mp3_data


def _split_sentences(text: str) -> list[str]:
    """Split text at sentence boundaries for chunked TTS."""
    import re
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s.strip() for s in sentences if s.strip()]


# Singleton
_engine: TTSEngine | None = None


def get_engine() -> TTSEngine:
    global _engine
    if _engine is None:
        _engine = TTSEngine()
    return _engine
