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

MIN_DC_TRIM_SAMPLES = 320
INT16_MIN = -32768.0
INT16_MAX = 32767.0
DEFAULT_SAMPLE_RATE = 16000
HOMOPHONE_CONFIDENCE_SCALE = 0.5


def extract_min_word_confidence(
    entries: list[dict[str, object]],
    text: str,
    homophone_words: Optional[frozenset[str]] = None,
) -> float:
    """Return the minimum per-word confidence from Kaldi word entries.

    When ``homophone_words`` is supplied (grid open-LM mode), matching tokens are
    rescaled by ``1 / HOMOPHONE_CONFIDENCE_SCALE`` (clamped to ``1.0``) to account
    for posterior-probability splitting across identical-sounding words.
    """
    if not entries:
        return 1.0 if text else 0.0
    scores: list[float] = []
    for entry in entries:
        word = str(entry.get("word", ""))
        if word == "[unk]":
            continue
        conf = float(entry.get("conf", 1.0))  # type: ignore[arg-type]
        if homophone_words and word in homophone_words:
            conf = min(1.0, conf / HOMOPHONE_CONFIDENCE_SCALE)
        scores.append(conf)
    return min(scores) if scores else 0.0


def preprocess_command_audio(audio_bytes: bytes, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """Losslessly remove DC offset without clipping soft leading consonants."""
    if not audio_bytes:
        return audio_bytes
    samples = np.frombuffer(audio_bytes, dtype=np.int16)
    if samples.size < MIN_DC_TRIM_SAMPLES:
        return audio_bytes
    centered = samples.astype(np.float32) - float(np.mean(samples))
    return np.clip(centered, INT16_MIN, INT16_MAX).astype(np.int16).tobytes()


class VoskEngine:
    """Offline command recognition via Vosk (Kaldi model shared across grammar recognizers)."""

    def __init__(self, model_path: str, sample_rate: int, config: GlobalAppConfig) -> None:
        self.config = config
        self.sample_rate = sample_rate
        self.model_path = model_path

        self.model: Optional[vosk.Model] = vosk.Model(model_path)
        self.recognizer: Optional[vosk.KaldiRecognizer] = vosk.KaldiRecognizer(self.model, sample_rate)
        self.recognizer.SetWords(True)
        self.recognizer.SetPartialWords(True)
        self.recognizer_lock = asyncio.Lock()

    def build_open_recognizer(self) -> vosk.KaldiRecognizer:
        """Create an unconstrained English LM ``KaldiRecognizer`` sharing the loaded model."""
        recognizer = vosk.KaldiRecognizer(self.model, self.sample_rate)
        recognizer.SetWords(True)
        recognizer.SetPartialWords(True)
        return recognizer

    def build_grammar_recognizer(self, words: Iterable[str]) -> vosk.KaldiRecognizer:
        """Create a lightweight FST candidate spotter sharing the loaded model (never executes directly)."""
        vocab = sorted({word.lower().strip() for word in words if word and word.strip()} | {"[unk]"})
        return vosk.KaldiRecognizer(self.model, self.sample_rate, json.dumps(vocab))

    def recognize_with_confidence_sync(
        self,
        recognizer: vosk.KaldiRecognizer,
        audio_bytes: bytes,
        homophone_words: Optional[frozenset[str]] = None,
    ) -> tuple[str, float]:
        """Run one recognizer on a preprocessed clip and return ``(lowercase_text, min_word_confidence)``."""
        if not audio_bytes:
            return "", 0.0
        cleaned_audio = preprocess_command_audio(audio_bytes=audio_bytes, sample_rate=self.sample_rate)
        recognizer.Reset()
        recognizer.AcceptWaveform(cleaned_audio)
        result = json.loads(recognizer.FinalResult())
        text = str(result.get("text", "")).strip().lower()
        min_conf = extract_min_word_confidence(
            entries=result.get("result", []),
            text=text,
            homophone_words=homophone_words,
        )
        return text, min_conf

    def recognize_open_with_confidence_sync(
        self,
        audio_bytes: bytes,
        homophone_words: Optional[frozenset[str]] = None,
    ) -> tuple[str, float]:
        """Run the unconstrained English LM recognizer and return ``(lowercase_text, min_word_confidence)``."""
        return self.recognize_with_confidence_sync(
            recognizer=self.recognizer,
            audio_bytes=audio_bytes,
            homophone_words=homophone_words,
        )

    def recognize_with_recognizer_sync(
        self,
        recognizer: vosk.KaldiRecognizer,
        audio_bytes: bytes,
    ) -> str:
        """Run one specific recognizer on a preprocessed PCM clip and return raw lowercase text."""
        text, _ = self.recognize_with_confidence_sync(recognizer=recognizer, audio_bytes=audio_bytes)
        return text

    def recognize_sync(self, audio_bytes: bytes, sample_rate: Optional[int] = None) -> str:
        """Run Vosk on one chunk synchronously; returns final text or empty string."""
        return self.recognize_with_recognizer_sync(recognizer=self.recognizer, audio_bytes=audio_bytes)

    async def recognize(self, audio_bytes: bytes, sample_rate: Optional[int] = None) -> str:
        """Thread-off ``recognize_sync`` behind the internal recognizer lock."""
        async with self.recognizer_lock:
            return await run_blocking(self.recognize_sync, audio_bytes, sample_rate, name="vosk-recognize")

    def recognize_words_sync(self, audio_bytes: bytes) -> list[RecognizedWord]:
        """Run Vosk on one clip and return each word with its start and end time."""
        if not audio_bytes:
            return []

        recognizer = vosk.KaldiRecognizer(self.model, self.sample_rate)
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
        async with self.recognizer_lock:
            return await run_blocking(self.recognize_words_sync, audio_bytes, name="vosk-recognize-words")

    async def shutdown(self) -> None:
        """Release the Kaldi recognizer and model under lock, then collect."""
        async with self.recognizer_lock:
            if getattr(self, "recognizer", None) is not None:
                del self.recognizer
                self.recognizer = None
            if getattr(self, "model", None) is not None:
                del self.model
                self.model = None
        gc.collect()
