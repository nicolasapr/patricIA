"""STT Engine — faster-whisper with local microphone capture"""

import logging
import queue
import threading
from typing import Callable

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

import config

logger = logging.getLogger(__name__)


class STTEngine:
    """Speech-to-text engine using faster-whisper + sounddevice."""

    def __init__(self):
        self.model_name = config.WHISPER_MODEL
        self.language = config.WHISPER_LANGUAGE
        self.compute_type = config.WHISPER_COMPUTE_TYPE
        self.device = config.WHISPER_DEVICE
        self.sample_rate = config.SAMPLE_RATE

        self._model: WhisperModel | None = None
        self._recording = False
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._stream = None
        self._thread: threading.Thread | None = None

    @property
    def model(self) -> WhisperModel:
        if self._model is None:
            logger.info("Loading faster-whisper model: %s (device=%s, compute=%s)",
                        self.model_name, self.device, self.compute_type)
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
            logger.info("Whisper model loaded")
        return self._model

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status):
        """sounddevice input stream callback."""
        if status:
            logger.warning("Audio status: %s", status)
        self._audio_queue.put(indata.copy())

    def _recording_loop(self, on_partial: Callable, on_final: Callable):
        """Background thread: collect audio + transcribe."""
        audio_buffer = []
        silence_frames = 0
        max_silence = int(self.sample_rate * 1.5)  # 1.5s of silence = end of speech

        while self._recording:
            try:
                chunk = self._audio_queue.get(timeout=0.5)
                audio_buffer.append(chunk)

                # Check for silence (simple energy-based)
                energy = np.abs(chunk).mean()
                if energy < 0.01:  # Threshold for silence
                    silence_frames += chunk.shape[0]
                else:
                    silence_frames = 0

                # If we have enough audio and silence, transcribe
                total_frames = sum(c.shape[0] for c in audio_buffer)
                if total_frames >= self.sample_rate * 0.5:  # At least 0.5s of audio
                    # Partial transcription
                    audio_data = np.concatenate(audio_buffer)
                    segments, _ = self.model.transcribe(
                        audio_data.flatten().astype(np.float32),
                        language=self.language,
                        vad_filter=True,
                    )
                    text = " ".join(s.text for s in segments).strip()
                    if text:
                        on_partial(text)

                # Final transcription on silence
                if silence_frames >= max_silence and len(audio_buffer) > 2:
                    audio_data = np.concatenate(audio_buffer)
                    segments, _ = self.model.transcribe(
                        audio_data.flatten().astype(np.float32),
                        language=self.language,
                        vad_filter=True,
                    )
                    text = " ".join(s.text for s in segments).strip()
                    if text:
                        on_final(text)
                    audio_buffer.clear()
                    silence_frames = 0

            except queue.Empty:
                continue
            except Exception as e:
                logger.error("STT error: %s", e)

        # Final transcription on stop
        if audio_buffer:
            try:
                audio_data = np.concatenate(audio_buffer)
                segments, _ = self.model.transcribe(
                    audio_data.flatten().astype(np.float32),
                    language=self.language,
                    vad_filter=True,
                )
                text = " ".join(s.text for s in segments).strip()
                if text:
                    on_final(text)
            except Exception as e:
                logger.error("STT error during final transcription on stop: %s", e)

        # Clear the queue to free up memory
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

    def start(self, on_partial: Callable, on_final: Callable):
        """Start recording from microphone.

        Args:
            on_partial: Callback for partial transcriptions (str)
            on_final: Callback for final transcriptions (str)
        """
        if self._recording:
            logger.warning("Already recording")
            return

        logger.info("Starting STT recording...")
        self._recording = True

        # Start audio stream
        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(self.sample_rate * config.AUDIO_CHUNK_MS / 1000),
            callback=self._audio_callback,
        )
        self._stream.start()

        # Start transcription thread
        self._thread = threading.Thread(
            target=self._recording_loop,
            args=(on_partial, on_final),
            daemon=True,
        )
        self._thread.start()

    def stop(self):
        """Stop recording and return any final transcription."""
        if not self._recording:
            return

        logger.info("Stopping STT recording...")
        self._recording = False

        if self._stream:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception as e:
                logger.error("Error closing audio stream: %s", e)
            finally:
                self._stream = None

        if self._thread:
            try:
                self._thread.join(timeout=5)
                if self._thread.is_alive():
                    logger.warning("STT thread did not terminate cleanly within timeout")
            except Exception as e:
                logger.error("Error joining STT thread: %s", e)
            finally:
                self._thread = None

    @property
    def is_recording(self) -> bool:
        return self._recording
