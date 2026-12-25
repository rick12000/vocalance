from __future__ import annotations

import asyncio
import bisect
import collections
import logging
import pathlib
import queue
import threading
import time
from typing import TYPE_CHECKING, Awaitable, Callable, Optional

import numpy as np

from vocalance.app.config.app_config import GlobalAppConfig, XASRConfig, bpe_vocab_artifact
from vocalance.app.lifecycle.worker import schedule_on_loop
from vocalance.app.services.dictation_flow.speech_recognition.transcript_state_manager import TranscriptStateManager

if TYPE_CHECKING:
    import sherpa_onnx

logger = logging.getLogger(__name__)

ASR_ASSETS = pathlib.Path(__file__).parent.parent.parent.parent / "assets" / "asr" / "chunk-480ms-model"


def bpe_vocab_path() -> pathlib.Path:
    """Path of the exported SentencePiece vocab used for hotword encoding."""
    return ASR_ASSETS / bpe_vocab_artifact().vocab_filename


INT16_SCALE = 1.0 / 32768.0
FEATURE_DIM = 80
DECODING_METHOD = "greedy_search"
BEAM_DECODING_METHOD = "modified_beam_search"
MAX_ACTIVE_PATHS = 4
HOTWORDS_SCORE = 2.0
MODELING_UNIT = "bpe"
PROVIDER = "cpu"
WORKER_STOP_TIMEOUT_SEC = 5.0
QUEUE_PUT_TIMEOUT_SEC = 1.0
WORKER_POLL_TIMEOUT_SEC = 0.1
SPAN_GAP_SEC = 0.6
SPAN_SPLIT_OFFSET_SEC = 0.45
TAIL_PADDING_SEC = 0.8

SpanText = list[tuple[int, str]]
AudioItem = tuple[bytes, int, int]


def letter_count(text: str) -> int:
    return sum(char.isalnum() for char in text)


def token_letter_times(tokens: list[str], timestamps: list[float]) -> list[float]:
    return [timestamp for token, timestamp in zip(tokens, timestamps) for _ in range(letter_count(token))]


class XASRStreamSession:

    def __init__(
        self,
        recognizer: sherpa_onnx.OnlineRecognizer,
        loop: asyncio.AbstractEventLoop,
        on_transcript: Callable[[SpanText, SpanText], Awaitable[None]],
        xasr_config: XASRConfig,
        sample_rate: int,
        provisional_words_override: Optional[int] = None,
        silence_commit_threshold_override: Optional[float] = None,
        hotwords: str = "",
    ) -> None:
        self.recognizer = recognizer
        self.loop = loop
        self.on_transcript = on_transcript

        provisional_words = provisional_words_override if provisional_words_override is not None else xasr_config.provisional_words
        self.tsm = TranscriptStateManager(
            stability_window=xasr_config.stability_window,
            provisional_words=provisional_words,
        )

        self.sample_rate = sample_rate
        self.stream = recognizer.create_stream(hotwords) if hotwords else recognizer.create_stream()
        self.audio_queue: queue.Queue[Optional[AudioItem]] = queue.Queue(maxsize=xasr_config.audio_queue_maxsize)
        self.closed = False
        self.dropped_chunks = 0
        self.last_provisional: SpanText = []
        self.span = 0
        self.span_splits: list[float] = []
        self.letter_times: list[float] = []
        self.hypothesis_words: list[str] = []
        self.fed_seconds = 0.0
        self.undelivered: collections.deque[tuple[SpanText, SpanText]] = collections.deque()
        self.undelivered_lock = threading.Lock()

        self.silence_commit_threshold = (
            silence_commit_threshold_override
            if silence_commit_threshold_override is not None
            else xasr_config.silence_commit_threshold_sec
        )
        self.last_hypothesis = ""
        self.hypothesis_stable_since = time.monotonic()
        self.silence_committed = False
        self.finalization_delta: SpanText = []

        self.session_start = time.monotonic()

        self.worker = threading.Thread(target=self.worker_loop, name="xasr-worker", daemon=True)
        self.worker.start()

    def start_new_span(self) -> None:
        self.span += 1
        self.add_silence(SPAN_GAP_SEC)

    def add_silence(self, seconds: float) -> None:
        silence = np.zeros(int(seconds * self.sample_rate), dtype=np.int16)
        self.add_audio_pcm16(silence.tobytes(), self.sample_rate)

    def add_audio_pcm16(self, audio_bytes: bytes, sample_rate: int) -> None:
        if not audio_bytes or self.closed:
            return
        item = (audio_bytes, sample_rate, self.span)
        try:
            self.audio_queue.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self.audio_queue.get_nowait()
        except queue.Empty:
            pass
        self.dropped_chunks += 1
        if self.dropped_chunks % 50 == 1:
            logger.warning("XASR worker backlog: dropped %s oldest audio chunks", self.dropped_chunks)
        try:
            self.audio_queue.put_nowait(item)
        except queue.Full:
            pass

    def stop(self) -> SpanText:
        self.closed = True
        try:
            self.audio_queue.put(None, timeout=QUEUE_PUT_TIMEOUT_SEC)
        except queue.Full:
            logger.warning("XASR queue full on stop; some tail audio may be lost")
        if self.worker.is_alive():
            self.worker.join(timeout=WORKER_STOP_TIMEOUT_SEC)
        self.finalize()
        with self.undelivered_lock:
            remaining = [run for committed, _ in self.undelivered for run in committed]
            self.undelivered.clear()
        return remaining + self.finalization_delta

    def worker_loop(self) -> None:
        while True:
            try:
                first = self.audio_queue.get(timeout=WORKER_POLL_TIMEOUT_SEC)
            except queue.Empty:
                continue
            if first is None:
                return
            batch: list[AudioItem] = [first]
            saw_sentinel = False
            while True:
                try:
                    item = self.audio_queue.get_nowait()
                except queue.Empty:
                    break
                if item is None:
                    saw_sentinel = True
                    break
                batch.append(item)
            try:
                self.process_batch(batch)
            except Exception:
                logger.exception("XASR worker error during batch processing")
            if saw_sentinel:
                return

    def process_batch(self, batch: list[AudioItem]) -> None:
        decode_start = time.monotonic()
        for audio_bytes, sample_rate, span in batch:
            while len(self.span_splits) < span:
                self.span_splits.append(self.fed_seconds + SPAN_SPLIT_OFFSET_SEC)
            samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) * INT16_SCALE
            if not samples.flags.c_contiguous:
                samples = np.ascontiguousarray(samples)
            self.stream.accept_waveform(sample_rate, samples)
            self.fed_seconds += len(samples) / sample_rate

        while self.recognizer.is_ready(self.stream):
            self.recognizer.decode_stream(self.stream)

        decode_ms = (time.monotonic() - decode_start) * 1000.0
        batch_audio_ms = sum(len(np.frombuffer(ab, dtype=np.int16)) / sr * 1000.0 for ab, sr, _ in batch)
        if batch_audio_ms > 0:
            rtf = decode_ms / batch_audio_ms
            if rtf > 1.0:
                logger.warning(
                    "XASR inference slower than real-time: RTF=%.2f (decode=%.1f ms, audio=%.1f ms)",
                    rtf,
                    decode_ms,
                    batch_audio_ms,
                )
            else:
                logger.debug(
                    "XASR decode RTF=%.3f (decode=%.1f ms, audio=%.1f ms, queue_depth=%d)",
                    rtf,
                    decode_ms,
                    batch_audio_ms,
                    self.audio_queue.qsize(),
                )

        self.dispatch_hypothesis()

    def dispatch_hypothesis(self) -> None:
        hypothesis = self.read_hypothesis()
        sent_before = self.tsm.sent_word_count
        committed_delta, provisional_text = self.tsm.update(hypothesis)

        committed = self.split_by_span(committed_delta, sent_before)
        provisional = self.split_by_span(provisional_text, self.tsm.committed_word_count)
        if committed or provisional != self.last_provisional:
            self.last_provisional = provisional
            self.emit(committed, provisional)

        self.maybe_silence_commit(hypothesis)

    def read_hypothesis(self) -> str:
        hypothesis = str(self.recognizer.get_result(self.stream)).strip()
        if self.span_splits:
            result = self.recognizer.get_result_all(self.stream)
            self.letter_times = token_letter_times(result.tokens, result.timestamps)
        self.hypothesis_words = hypothesis.split()
        return hypothesis

    def split_by_span(self, text: str, first_index: int) -> SpanText:
        words = text.split()
        if not words:
            return []
        if not self.span_splits:
            return [(0, " ".join(words))]

        runs: list[tuple[int, list[str]]] = []
        letters_before = letter_count("".join(self.hypothesis_words[:first_index]))
        for word in words:
            if runs and not letter_count(word):
                runs[-1][1].append(word)
                continue
            times = self.letter_times
            spoken_at = times[min(letters_before, len(times) - 1)] if times else self.fed_seconds
            letters_before += letter_count(word)
            span = bisect.bisect_right(self.span_splits, spoken_at)
            if runs and runs[-1][0] == span:
                runs[-1][1].append(word)
            else:
                runs.append((span, [word]))
        return [(span, " ".join(run)) for span, run in runs]

    def maybe_silence_commit(self, hypothesis: str) -> None:
        now = time.monotonic()
        if hypothesis != self.last_hypothesis:
            self.last_hypothesis = hypothesis
            self.hypothesis_stable_since = now
            self.silence_committed = False
            return

        if self.silence_committed:
            return

        elapsed = now - self.hypothesis_stable_since
        if elapsed < self.silence_commit_threshold:
            return

        self.silence_committed = True
        sent_before = self.tsm.sent_word_count
        silence_delta = self.tsm.finalize(hypothesis)
        committed = self.split_by_span(silence_delta, sent_before)
        if committed or self.last_provisional:
            self.last_provisional = []
            self.emit(committed, [])
        logger.debug("XASR silence commit after %.1f s: delta=%r", elapsed, silence_delta[:60])

    def utterance_idle_seconds(self) -> Optional[float]:
        if not self.last_hypothesis:
            return None
        return time.monotonic() - self.hypothesis_stable_since

    def mark_transcript_active(self) -> None:
        self.hypothesis_stable_since = time.monotonic()

    def finalize(self) -> None:
        try:
            self.stream.accept_waveform(self.sample_rate, np.zeros(int(TAIL_PADDING_SEC * self.sample_rate), dtype=np.float32))
            self.stream.input_finished()
        except Exception:
            logger.warning("XASR stream.input_finished() raised", exc_info=True)

        try:
            while self.recognizer.is_ready(self.stream):
                self.recognizer.decode_stream(self.stream)
        except Exception:
            logger.warning("XASR final decode raised", exc_info=True)

        try:
            final_hypothesis = self.read_hypothesis()
            sent_before = self.tsm.sent_word_count
            final_delta = self.tsm.finalize(final_hypothesis)
            logger.debug(
                "XASR finalization: delta=%r, session_elapsed=%.1f s",
                final_delta[:60] if final_delta else "",
                time.monotonic() - self.session_start,
            )
            self.finalization_delta = self.split_by_span(final_delta, sent_before)
        except Exception:
            logger.exception("XASR finalization error")

    def emit(self, committed: SpanText, provisional: SpanText) -> None:
        with self.undelivered_lock:
            self.undelivered.append((committed, provisional))
        coro = self.deliver()
        try:
            schedule_on_loop(self.loop, coro)
        except RuntimeError:
            coro.close()

    async def deliver(self) -> None:
        while True:
            with self.undelivered_lock:
                if not self.undelivered:
                    return
                committed, provisional = self.undelivered.popleft()
            await self.on_transcript(committed, provisional)


class XASREngine:

    def __init__(self, config: GlobalAppConfig) -> None:
        self.config = config
        self.recognizer: Optional[sherpa_onnx.OnlineRecognizer] = None
        self.hotwords_enabled = False
        self.load_recognizer()

    def load_recognizer(self) -> None:
        import sherpa_onnx

        xasr = self.config.stt.xasr
        vocab = bpe_vocab_path()
        logger.info("Loading X-ASR model from %s (num_threads=%d)", ASR_ASSETS, xasr.num_threads)
        common = dict(
            tokens=str(ASR_ASSETS / "tokens.txt"),
            encoder=str(ASR_ASSETS / "encoder-480ms.onnx"),
            decoder=str(ASR_ASSETS / "decoder-480ms.onnx"),
            joiner=str(ASR_ASSETS / "joiner-480ms.onnx"),
            num_threads=xasr.num_threads,
            sample_rate=self.config.stt.sample_rate,
            feature_dim=FEATURE_DIM,
            enable_endpoint_detection=False,
            provider=PROVIDER,
        )
        logger.info("X-ASR BPE vocab path=%s exists=%s", vocab, vocab.is_file())
        if vocab.is_file():
            try:
                self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
                    **common,
                    decoding_method=BEAM_DECODING_METHOD,
                    max_active_paths=MAX_ACTIVE_PATHS,
                    hotwords_score=HOTWORDS_SCORE,
                    modeling_unit=MODELING_UNIT,
                    bpe_vocab=str(vocab),
                )
                self.hotwords_enabled = True
                logger.info(
                    "X-ASR recognizer loaded: decoding=%s hotwords_enabled=%s max_active_paths=%s hotwords_score=%s",
                    BEAM_DECODING_METHOD,
                    True,
                    MAX_ACTIVE_PATHS,
                    HOTWORDS_SCORE,
                )
                return
            except Exception:
                logger.exception("Beam search init failed; loading greedy search without hotwords")
        else:
            logger.info("X-ASR BPE vocab missing; hotwords are inactive and decoding stays greedy_search")
        self.recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            **common,
            decoding_method=DECODING_METHOD,
        )
        self.hotwords_enabled = False
        logger.info("X-ASR recognizer loaded: decoding=%s hotwords_enabled=%s", DECODING_METHOD, False)

    def create_session(
        self,
        loop: asyncio.AbstractEventLoop,
        on_transcript: Callable[[SpanText, SpanText], Awaitable[None]],
        provisional_words_override: Optional[int] = None,
        silence_commit_threshold_override: Optional[float] = None,
        hotwords: str = "",
    ) -> XASRStreamSession:
        if self.recognizer is None:
            raise RuntimeError("XASREngine: recognizer not loaded")
        applied = hotwords if self.hotwords_enabled and hotwords else ""
        logger.info(
            "X-ASR session: hotwords_enabled=%s requested=%r applied=%r",
            self.hotwords_enabled,
            hotwords,
            applied,
        )
        return XASRStreamSession(
            recognizer=self.recognizer,
            loop=loop,
            on_transcript=on_transcript,
            xasr_config=self.config.stt.xasr,
            sample_rate=self.config.stt.sample_rate,
            provisional_words_override=provisional_words_override,
            silence_commit_threshold_override=silence_commit_threshold_override,
            hotwords=applied,
        )

    async def shutdown(self) -> None:
        logger.info("XASREngine shutting down")
        self.recognizer = None
        logger.info("XASREngine shutdown complete")
