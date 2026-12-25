from __future__ import annotations

import asyncio
import gc
import json
from typing import Iterable, Optional

import numpy as np
import vosk

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.events.core_events import RecognizedWord
from vocalance.app.lifecycle.worker import run_blocking


def preprocess_command_audio(audio_bytes: bytes, sample_rate: int = 16000) -> bytes:
    """Remove DC offset and trim excessive leading/trailing silence (keeping 60 ms pad)."""
    if not audio_bytes:
        return audio_bytes
    samples = np.frombuffer(audio_bytes, dtype=np.int16)
    if samples.size < 320:
        return audio_bytes

    centered = samples.astype(np.float32) - float(np.mean(samples))
    frame_size = max(1, int(sample_rate * 0.02))  # 20 ms frames
    n_frames = len(centered) // frame_size
    if n_frames < 5:
        return np.clip(centered, -32768.0, 32767.0).astype(np.int16).tobytes()

    framed = centered[: n_frames * frame_size].reshape(n_frames, frame_size)
    rms = np.sqrt(np.mean(framed * framed, axis=1))
    peak_rms = float(np.max(rms))
    if peak_rms <= 1.0:
        return audio_bytes

    # Keep frames above 8% of clip peak RMS, with 3 frames (60 ms) of lead/tail padding.
    active = np.flatnonzero(rms >= peak_rms * 0.08)
    if active.size == 0:
        return np.clip(centered, -32768.0, 32767.0).astype(np.int16).tobytes()

    start_idx = max(0, int(active[0]) - 3) * frame_size
    end_idx = min(len(centered), (int(active[-1]) + 4) * frame_size)
    trimmed = centered[start_idx:end_idx]
    return np.clip(trimmed, -32768.0, 32767.0).astype(np.int16).tobytes()


class VoskEngine:
    """Offline command recognition via Vosk (Kaldi model shared across grammar recognizers)."""

    def __init__(self, model_path: str, sample_rate: int, config: GlobalAppConfig) -> None:
        self.config = config
        self._sample_rate = sample_rate
        self._model_path = model_path

        self._model = vosk.Model(model_path)
        self._recognizer = vosk.KaldiRecognizer(self._model, sample_rate)
        self._recognizer_lock = asyncio.Lock()

    def build_grammar_recognizer(self, words: Iterable[str]) -> vosk.KaldiRecognizer:
        """Create a lightweight FST-constrained ``KaldiRecognizer`` sharing the loaded model."""
        vocab = sorted({w.lower().strip() for w in words if w and w.strip()} | {"[unk]"})
        return vosk.KaldiRecognizer(self._model, self._sample_rate, json.dumps(vocab))

    def recognize_with_recognizer_sync(
        self,
        recognizer: vosk.KaldiRecognizer,
        audio_bytes: bytes,
    ) -> str:
        """Run one specific recognizer on a preprocessed PCM clip and return raw lowercase text."""
        if not audio_bytes:
            return ""
        cleaned_audio = preprocess_command_audio(audio_bytes, self._sample_rate)
        recognizer.Reset()
        recognizer.AcceptWaveform(cleaned_audio)
        result = json.loads(recognizer.FinalResult())
        return str(result.get("text", "")).strip().lower()

    def recognize_sync(self, audio_bytes: bytes, sample_rate: Optional[int] = None) -> str:
        """Run Vosk on one chunk synchronously; returns final text or empty string."""
        return self.recognize_with_recognizer_sync(self._recognizer, audio_bytes)

    async def recognize(self, audio_bytes: bytes, sample_rate: Optional[int] = None) -> str:
        """Thread-off ``recognize_sync`` behind the internal recognizer lock."""
        async with self._recognizer_lock:
            return await run_blocking(self.recognize_sync, audio_bytes, sample_rate, name="vosk-recognize")

    def recognize_words_sync(self, audio_bytes: bytes) -> list[RecognizedWord]:
        """Run Vosk on one clip and return each word with its start and end time."""
        if not audio_bytes:
            return []

        recognizer = vosk.KaldiRecognizer(self._model, self._sample_rate)
        recognizer.SetWords(True)
        results = []
        if recognizer.AcceptWaveform(audio_bytes):
            results.append(json.loads(recognizer.Result()))
        results.append(json.loads(recognizer.FinalResult()))
        return [
            RecognizedWord(word=word["word"], start=word["start"], end=word["end"])
            for result in results
            for word in result.get("result", [])
        ]

    async def recognize_words(self, audio_bytes: bytes) -> list[RecognizedWord]:
        """Thread-off ``recognize_words_sync`` behind the internal recognizer lock."""
        async with self._recognizer_lock:
            return await run_blocking(self.recognize_words_sync, audio_bytes, name="vosk-recognize-words")

    async def shutdown(self) -> None:
        """Release the Kaldi recognizer and model under lock, then collect."""
        async with self._recognizer_lock:
            if getattr(self, "_recognizer", None) is not None:
                del self._recognizer
                self._recognizer = None
            if getattr(self, "_model", None) is not None:
                del self._model
                self._model = None
        gc.collect()
