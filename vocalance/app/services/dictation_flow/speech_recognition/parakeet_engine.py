from __future__ import annotations

import logging
import os
import pathlib
import threading
import time
from typing import TYPE_CHECKING, Optional

import numpy as np

from vocalance.app.config.app_config import GlobalAppConfig, ParakeetConfig, asr_model_artifact
from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import (
    AudioSpan,
    join_transcript_segments,
    split_at_pauses,
)

if TYPE_CHECKING:
    import sherpa_onnx

logger = logging.getLogger(__name__)

PROVIDER = "cpu"
MODEL_TYPE = "nemo_transducer"
DECODING_METHOD = "greedy_search"
WARMUP_SECONDS = 0.5
TARGET_PEAK = 0.7
MIN_PEAK_FOR_NORMALIZATION = 0.005
MAX_NORMALIZATION_GAIN = 5.0


def resolve_parakeet_threads(configured: int) -> int:
    """Resolve ONNX Runtime thread count: 0 auto-tunes to ``clamp(cpu_count // 2, 2, 4)``."""
    if configured > 0:
        return configured
    cpus = os.cpu_count() or 4
    return max(2, min(4, cpus // 2))


def default_parakeet_model_dir(config: GlobalAppConfig) -> pathlib.Path:
    """Resolve the Parakeet ONNX model directory from config assets root or package fallback."""
    artifact = asr_model_artifact()
    assets_root = config.asset_paths.assets_root
    if assets_root is not None:
        return assets_root / "asr" / artifact.local_folder_name
    return pathlib.Path(__file__).parent.parent.parent.parent / "assets" / "asr" / artifact.local_folder_name


def normalize_audio_gain(samples: np.ndarray) -> np.ndarray:
    """Scale quiet speech toward ``TARGET_PEAK`` without amplifying pure silence/noise.

    Works around upstream ``sherpa-onnx`` frontend degradation on very quiet input
    (``k2-fsa/sherpa-onnx#4024``).
    """
    if samples.size == 0:
        return samples
    peak = float(np.max(np.abs(samples)))
    if peak < MIN_PEAK_FOR_NORMALIZATION or peak >= TARGET_PEAK:
        return samples
    gain = min(MAX_NORMALIZATION_GAIN, TARGET_PEAK / peak)
    return np.clip(samples * gain, -1.0, 1.0).astype(np.float32, copy=False)


class ParakeetEngine:
    """Offline CPU NVIDIA Parakeet TDT 0.6B v2 recognizer backed by ``sherpa-onnx``.

    Long audio spans are split at quiet pauses (never mid-word) into <=30 s
    chunks before decoding, then joined cleanly. Runs on CPU/RAM with zero GPU
    requirement.
    """

    def __init__(self, config: GlobalAppConfig, model_dir: Optional[pathlib.Path] = None) -> None:
        self.config = config
        self.parakeet_config: ParakeetConfig = config.stt.parakeet
        self.sample_rate: int = config.stt.sample_rate
        self.model_dir: pathlib.Path = model_dir if model_dir is not None else default_parakeet_model_dir(config)
        self.recognizer: Optional[sherpa_onnx.OfflineRecognizer] = None
        self.decode_lock = threading.Lock()
        self.load_recognizer()

    def load_recognizer(self) -> None:
        import sherpa_onnx

        threads = resolve_parakeet_threads(self.parakeet_config.num_threads)
        encoder_path = self.model_dir / "encoder.int8.onnx"
        decoder_path = self.model_dir / "decoder.int8.onnx"
        joiner_path = self.model_dir / "joiner.int8.onnx"
        tokens_path = self.model_dir / "tokens.txt"

        logger.info("Loading Parakeet TDT 0.6B v2 model from %s (threads=%d)", self.model_dir, threads)
        load_start = time.monotonic()
        self.recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(encoder_path),
            decoder=str(decoder_path),
            joiner=str(joiner_path),
            tokens=str(tokens_path),
            num_threads=threads,
            sample_rate=self.sample_rate,
            decoding_method=DECODING_METHOD,
            model_type=MODEL_TYPE,
            provider=PROVIDER,
        )
        logger.info("Parakeet TDT loaded in %.2fs", time.monotonic() - load_start)
        self.warmup()

    def warmup(self) -> None:
        """Run a short silent decode off the dictation path to prime ORT kernels/threadpool."""
        try:
            warm_samples = np.zeros(int(self.sample_rate * WARMUP_SECONDS), dtype=np.float32)
            self.decode_chunk(warm_samples, self.sample_rate)
            logger.debug("Parakeet ONNX warm-up complete")
        except (RuntimeError, OSError, ValueError):
            logger.warning("Parakeet ONNX warm-up failed (continuing without warm-up)", exc_info=True)

    def decode_chunk(self, samples: np.ndarray, sample_rate: int) -> str:
        if self.recognizer is None:
            raise RuntimeError("ParakeetEngine recognizer is not initialized")
        if samples.dtype != np.float32 or not samples.flags.c_contiguous:
            samples = np.ascontiguousarray(samples, dtype=np.float32)

        stream = self.recognizer.create_stream()
        stream.accept_waveform(sample_rate, samples)
        self.recognizer.decode_stream(stream)
        return str(stream.result.text).strip()

    def transcribe_pcm(self, samples: np.ndarray, sample_rate: int | None = None) -> str:
        """Transcribe float32 mono PCM, splitting at quiet pauses when longer than the cap."""
        sample_rate_hz = sample_rate if sample_rate is not None else self.sample_rate
        if samples.size == 0:
            return ""
        cfg = self.parakeet_config
        duration = float(samples.size) / float(sample_rate_hz)
        if duration < cfg.min_audio_seconds:
            logger.debug("Skipping ultra-short audio span (%.3fs < %.3fs)", duration, cfg.min_audio_seconds)
            return ""

        prepared = normalize_audio_gain(samples) if cfg.normalize_gain else samples
        chunks = split_at_pauses(
            prepared,
            sample_rate_hz,
            max_segment_seconds=cfg.max_segment_seconds,
            search_seconds=cfg.pause_search_seconds,
            pause_window_ms=cfg.pause_window_ms,
            pause_energy_ratio=cfg.pause_energy_ratio,
            tail_allowance_seconds=cfg.tail_allowance_seconds,
        )

        decode_start = time.monotonic()
        parts: list[str] = []
        with self.decode_lock:
            if self.recognizer is None:
                return ""
            for chunk in chunks:
                text = self.decode_chunk(chunk, sample_rate_hz)
                if text:
                    parts.append(text)
        elapsed_ms = (time.monotonic() - decode_start) * 1000.0
        rtf = (elapsed_ms / 1000.0) / duration if duration > 0 else 0.0
        logger.debug(
            "Parakeet decode: audio=%.2fs chunks=%d time=%.1fms RTF=%.3f",
            duration,
            len(chunks),
            elapsed_ms,
            rtf,
        )
        return join_transcript_segments(parts)

    def transcribe_spans(self, spans: list[AudioSpan]) -> list[tuple[AudioSpan, str]]:
        """Transcribe each modifier span independently so modifier boundaries remain exact."""
        results: list[tuple[AudioSpan, str]] = []
        for span in spans:
            text = self.transcribe_pcm(span.samples, span.sample_rate)
            if text:
                results.append((span, text))
        return results

    async def shutdown(self) -> None:
        with self.decode_lock:
            self.recognizer = None
        logger.info("ParakeetEngine shut down")
