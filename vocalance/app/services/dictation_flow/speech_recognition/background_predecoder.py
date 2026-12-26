from __future__ import annotations

import logging
import queue
import threading
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import AudioSpan

logger = logging.getLogger(__name__)

DEFAULT_DRAIN_TIMEOUT_SECONDS = 60.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0


@dataclass
class PredecodeJob:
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
        self.engine_provider = engine_provider
        self.work_queue: queue.Queue[Optional[PredecodeJob]] = queue.Queue()
        self.condition = threading.Condition()
        self.worker: Optional[threading.Thread] = None
        self.closing = False
        self.session_gen = 0
        self.next_seq = 0
        self.inflight = 0
        self.results: list[tuple[int, AudioSpan, str]] = []

    def ensure_worker_locked(self) -> None:
        if self.closing:
            return
        if self.worker is not None and self.worker.is_alive():
            return
        self.worker = threading.Thread(
            target=self.worker_loop,
            name="parakeet-predecode",
            daemon=True,
        )
        self.worker.start()

    def start_session(self) -> int:
        """Reset results for a new dictation session and invalidate any stale jobs."""
        with self.condition:
            self.session_gen += 1
            self.next_seq = 0
            self.results.clear()
            return self.session_gen

    def submit(self, span: AudioSpan) -> bool:
        """Enqueue a sealed audio span for background transcription. Returns False if closing/empty."""
        if span.samples.size == 0:
            return False
        with self.condition:
            if self.closing:
                return False
            self.ensure_worker_locked()
            seq = self.next_seq
            self.next_seq += 1
            self.inflight += 1
            job = PredecodeJob(session_gen=self.session_gen, seq=seq, span=span)
        self.work_queue.put(job)
        return True

    def worker_loop(self) -> None:
        while True:
            job = self.work_queue.get()
            if job is None:
                return

            with self.condition:
                is_current = (not self.closing) and (job.session_gen == self.session_gen)
                engine = self.engine_provider() if is_current else None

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

            with self.condition:
                if job.session_gen == self.session_gen and not self.closing and text:
                    self.results.append((job.seq, meta_span, text))
                self.inflight = max(0, self.inflight - 1)
                if self.inflight == 0:
                    self.condition.notify_all()

    def drain_results(self, timeout: float = DEFAULT_DRAIN_TIMEOUT_SECONDS) -> list[tuple[AudioSpan, str]]:
        """Wait for all queued chunks in the current session and return them in spoken order."""
        with self.condition:
            target_gen = self.session_gen
            if self.inflight > 0 and self.worker is not None and self.worker.is_alive():
                self.condition.wait_for(
                    lambda: self.inflight == 0 or self.closing or self.session_gen != target_gen,
                    timeout=timeout,
                )
            if self.inflight > 0 and not self.closing and self.session_gen == target_gen:
                logger.warning("Timed out waiting for %d background pre-decode chunk(s)", self.inflight)
            if self.session_gen != target_gen:
                return []
            ordered = sorted(self.results, key=lambda item: item[0])
            self.results.clear()
            return [(span, text) for _seq, span, text in ordered]

    def has_pending_or_results(self) -> bool:
        with self.condition:
            return self.inflight > 0 or bool(self.results)

    def discard_session(self) -> None:
        """Invalidate current session results without blocking on an active native decode."""
        with self.condition:
            self.session_gen += 1
            self.next_seq = 0
            self.results.clear()
            self.condition.notify_all()

    def shutdown(self, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Signal the worker thread to exit, drop queued work, and wait for clean teardown."""
        with self.condition:
            self.closing = True
            self.session_gen += 1
            self.results.clear()
            worker = self.worker
            self.condition.notify_all()

        if worker is None or not worker.is_alive():
            return

        # Drain unstarted jobs so shutdown does not decode discarded audio.
        while True:
            try:
                dropped = self.work_queue.get_nowait()
            except queue.Empty:
                break
            if dropped is None:
                continue
            with self.condition:
                self.inflight = max(0, self.inflight - 1)
                if self.inflight == 0:
                    self.condition.notify_all()

        self.work_queue.put(None)
        worker.join(timeout=timeout)
        if worker.is_alive():
            logger.warning("BackgroundChunkPredecoder worker did not stop within %.1fs", timeout)
        with self.condition:
            self.worker = None
            self.condition.notify_all()
