from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import AudioSpan

logger = logging.getLogger(__name__)


@dataclass
class _PredecodeJob:
    session_gen: int
    seq: int
    span: AudioSpan


class BackgroundChunkPredecoder:
    """Single-worker FIFO pre-decoder for sealed dictation chunks.

    Runs sequential CPU inference on one dedicated background thread so
    multi-minute dictations are transcribed incrementally at natural pauses
    instead of stalling on stop. Once a chunk is decoded into text, its PCM
    samples are dropped immediately to keep memory flat.
    """

    def __init__(self, engine_provider: Callable[[], Optional[object]]) -> None:
        self._engine_provider = engine_provider
        self._queue: queue.Queue[Optional[_PredecodeJob]] = queue.Queue()
        self._cond = threading.Condition()
        self._worker: Optional[threading.Thread] = None
        self._closing = False
        self._session_gen = 0
        self._next_seq = 0
        self._inflight = 0
        self._results: list[tuple[int, AudioSpan, str]] = []

    def _ensure_worker_locked(self) -> None:
        if self._closing:
            return
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="parakeet-predecode",
            daemon=True,
        )
        self._worker.start()

    def start_session(self) -> int:
        """Reset results for a new dictation session and invalidate any stale jobs."""
        with self._cond:
            self._session_gen += 1
            self._next_seq = 0
            self._results.clear()
            return self._session_gen

    def submit(self, span: AudioSpan) -> bool:
        """Enqueue a sealed audio span for background transcription. Returns False if closing/empty."""
        if span.samples.size == 0:
            return False
        with self._cond:
            if self._closing:
                return False
            self._ensure_worker_locked()
            seq = self._next_seq
            self._next_seq += 1
            self._inflight += 1
            job = _PredecodeJob(session_gen=self._session_gen, seq=seq, span=span)
        self._queue.put(job)
        return True

    def _worker_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return

            with self._cond:
                is_current = (not self._closing) and (job.session_gen == self._session_gen)
                engine = self._engine_provider() if is_current else None

            text = ""
            if is_current and engine is not None:
                try:
                    text = str(engine.transcribe_pcm(job.span.samples, job.span.sample_rate))
                except Exception:
                    logger.exception("Background Parakeet chunk pre-decode failed (seq=%d)", job.seq)
                    text = ""

            # Free PCM samples immediately after decode so long sessions keep flat RAM.
            meta_span = AudioSpan(
                samples=np.empty(0, dtype=np.float32),
                sample_rate=job.span.sample_rate,
                modifiers=set(job.span.modifiers),
                explicit_modifiers=set(job.span.explicit_modifiers),
                group_id=job.span.group_id,
            )

            with self._cond:
                if job.session_gen == self._session_gen and not self._closing and text:
                    self._results.append((job.seq, meta_span, text))
                self._inflight = max(0, self._inflight - 1)
                if self._inflight == 0:
                    self._cond.notify_all()

    def drain_results(self, timeout: float = 60.0) -> list[tuple[AudioSpan, str]]:
        """Wait for all queued chunks in the current session and return them in spoken order."""
        with self._cond:
            target_gen = self._session_gen
            if self._inflight > 0 and self._worker is not None and self._worker.is_alive():
                self._cond.wait_for(
                    lambda: self._inflight == 0 or self._closing or self._session_gen != target_gen,
                    timeout=timeout,
                )
            if self._inflight > 0 and not self._closing and self._session_gen == target_gen:
                logger.warning("Timed out waiting for %d background pre-decode chunk(s)", self._inflight)
            if self._session_gen != target_gen:
                return []
            ordered = sorted(self._results, key=lambda item: item[0])
            self._results.clear()
            return [(span, text) for _seq, span, text in ordered]

    def has_pending_or_results(self) -> bool:
        with self._cond:
            return self._inflight > 0 or bool(self._results)

    def discard_session(self) -> None:
        """Invalidate current session results without blocking on an active native decode."""
        with self._cond:
            self._session_gen += 1
            self._next_seq = 0
            self._results.clear()
            self._cond.notify_all()

    def shutdown(self, timeout: float = 5.0) -> None:
        """Signal the worker thread to exit, drop queued work, and wait for clean teardown."""
        with self._cond:
            self._closing = True
            self._session_gen += 1
            self._results.clear()
            worker = self._worker
            self._cond.notify_all()

        if worker is None or not worker.is_alive():
            return

        # Drain unstarted jobs so shutdown does not decode discarded audio.
        while True:
            try:
                dropped = self._queue.get_nowait()
            except queue.Empty:
                break
            if dropped is None:
                continue
            with self._cond:
                self._inflight = max(0, self._inflight - 1)
                if self._inflight == 0:
                    self._cond.notify_all()

        self._queue.put(None)
        worker.join(timeout=timeout)
        if worker.is_alive():
            logger.warning("BackgroundChunkPredecoder worker did not stop within %.1fs", timeout)
        with self._cond:
            self._worker = None
            self._cond.notify_all()
