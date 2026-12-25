from __future__ import annotations

import asyncio
import gc
import json
import logging
import queue
import threading
import time
from typing import Iterable, Optional, Union, get_args

import vosk

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.config.command_types import PauseCommand, ResumeCommand
from vocalance.app.event_bus import EventBus
from vocalance.app.events.command_events import SystemControlCommandParsedEvent
from vocalance.app.events.command_management_events import CommandMappingsUpdatedEvent
from vocalance.app.events.core_events import (
    CommandAudioSegmentReadyEvent,
    CommandTextRecognizedEvent,
    SegmentedAudioChunkEvent,
    SettingsChangedEvent,
)
from vocalance.app.events.dictation_events import (
    DictationControlAction,
    DictationControlEvent,
    DictationModeDisableOthersEvent,
    DictationModifierId,
    DictationPausedStateEvent,
)
from vocalance.app.events.grid_events import GridStateEvent
from vocalance.app.events.mark_events import MarksChangedEventData
from vocalance.app.lifecycle.worker import run_blocking, schedule_on_loop_callback
from vocalance.app.services.base_service import Service
from vocalance.app.services.command_flow.parsing.command_projection import load_action_map
from vocalance.app.services.command_flow.parsing.text_command_parse import SYSTEM_CONTROL_PHRASES, build_triggers_from_config
from vocalance.app.services.command_flow.speech_recognition.vosk_engine import VoskEngine
from vocalance.app.services.storage.storage_models import MarksData
from vocalance.app.services.storage.storage_service import StorageService
from vocalance.app.utils.number_parser import NUMBER_WORDS, SCALE_WORDS, parse_number

logger = logging.getLogger(__name__)

WORKER_POLL_TIMEOUT_SEC = 0.05
WORKER_STOP_TIMEOUT_SEC = 3.0
WORK_QUEUE_MAXSIZE = 256

_StreamChunkItem = tuple[str, bytes, bool, Optional[int]]
_SegmentReadyItem = tuple[str, bytes, int, int]
_WorkItem = Union[_StreamChunkItem, _SegmentReadyItem]


def compute_strict_prefixes(phrases: Iterable[str]) -> frozenset[str]:
    """Return every phrase that is a strict word-prefix of at least one other phrase."""
    norm = {" ".join(p.lower().strip().split()) for p in phrases if p and p.strip()}
    prefixes: set[str] = set()
    for p in norm:
        words = p.split()
        for i in range(1, len(words)):
            candidate = " ".join(words[:i])
            if candidate in norm:
                prefixes.add(candidate)
    return frozenset(prefixes)


def clean_vosk_text(raw: str) -> str:
    """Strip Kaldi ``[unk]`` tokens and normalize whitespace."""
    if not raw:
        return ""
    return " ".join(tok for tok in raw.lower().split() if tok != "[unk]").strip()


def collapse_duplicate_word(text: str) -> str:
    """Collapse an accidental stuttered repeat of the same word (e.g. 'click click' -> 'click')."""
    words = text.split()
    if len(words) >= 2 and len(set(words)) == 1:
        return words[0]
    return text


class CommandSpeechService(Service):
    """Grammar-constrained Vosk with fast-highway dispatch and parallel dictation control."""

    def __init__(
        self,
        event_bus: EventBus,
        config: GlobalAppConfig,
        storage: StorageService,
    ) -> None:
        super().__init__(event_bus)
        self._config = config
        self._storage = storage

        self.vosk_engine: Optional[VoskEngine] = None
        self._cmd_rec: Optional[vosk.KaldiRecognizer] = None
        self._grid_rec: Optional[vosk.KaldiRecognizer] = None
        self._paused_rec: Optional[vosk.KaldiRecognizer] = None
        self._dictation_ctrl_rec: Optional[vosk.KaldiRecognizer] = None

        self._fast_highway: frozenset[str] = frozenset()
        self._dictation_phrase_to_action: dict[str, DictationControlAction] = {}
        self._create_mark_prefix: str = config.mark.triggers.create_mark.lower().strip()

        self._state_lock = threading.Lock()
        self._work_queue: queue.Queue[Optional[_WorkItem]] = queue.Queue(maxsize=WORK_QUEUE_MAXSIZE)
        self._worker: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

        self._dictation_active: bool = False
        self._dictation_paused: bool = False
        self._system_paused: bool = False
        self._grid_max_cell_count: Optional[int] = None

        # Per-utterance streaming state (worker-thread owned)
        self._utterance_dispatched: bool = False
        self._last_dispatched_utterance_id: int = -1
        self._in_stream_utterance: bool = False
        self._last_partial: str = ""
        self._partial_stable_count: int = 0

        self.subscribe(SegmentedAudioChunkEvent, self._handle_segmented_chunk)
        self.subscribe(CommandAudioSegmentReadyEvent, self._handle_command_audio_segment)
        self.subscribe(DictationModeDisableOthersEvent, self._handle_dictation_mode_change)
        self.subscribe(DictationPausedStateEvent, self._handle_dictation_paused)
        self.subscribe(SystemControlCommandParsedEvent, self._handle_system_control)
        self.subscribe(GridStateEvent, self._handle_grid_state)
        self.subscribe(CommandMappingsUpdatedEvent, self._handle_vocabulary_changed)
        self.subscribe(MarksChangedEventData, self._handle_vocabulary_changed)
        self.subscribe(SettingsChangedEvent, self._handle_settings_changed)

    async def initialize(self) -> bool:
        """Load Vosk on a daemon worker thread, compile grammars, and start worker."""
        self._loop = asyncio.get_running_loop()
        cfg = self._config

        def _load_vosk() -> VoskEngine:
            return VoskEngine(
                model_path=cfg.asset_paths.get_vosk_model_path(),
                sample_rate=cfg.stt.sample_rate,
                config=cfg,
            )

        self.vosk_engine = await run_blocking(_load_vosk, name="vosk-load")
        self._paused_rec = self.vosk_engine.build_grammar_recognizer(["resume"])
        await self._rebuild_grid_grammar()
        await self._rebuild_dictation_grammar()
        await self._rebuild_command_grammar()
        self._start_worker()
        logger.info("CommandSpeechService (grammar Vosk + fast highway) initialized")
        return True

    def _start_worker(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        self._worker = threading.Thread(target=self._worker_loop, name="vosk-worker", daemon=True)
        self._worker.start()

    def _stop_worker(self) -> None:
        worker = self._worker
        if worker is None:
            return
        self._worker = None
        try:
            self._work_queue.put(None, timeout=1.0)
        except queue.Full:
            pass
        if worker.is_alive():
            worker.join(timeout=WORKER_STOP_TIMEOUT_SEC)

    def _build_dictation_control_map(self) -> dict[str, DictationControlAction]:
        d = self._config.dictation
        mapping: dict[str, DictationControlAction] = {
            " ".join(d.stop_trigger.lower().split()): "stop",
            " ".join(d.pause_trigger.lower().split()): "pause",
        }
        for mod in get_args(DictationModifierId):
            phrase = " ".join(getattr(d, f"modifier_{mod}_phrase").lower().split())
            if phrase:
                mapping[phrase] = mod
        return mapping

    async def _rebuild_grid_grammar(self) -> None:
        if self.vosk_engine is None:
            return
        g = self._config.grid
        grid_entries: set[str] = {
            g.show_grid_phrase.lower(),
            g.hover_grid_phrase.lower(),
            g.drag_grid_phrase.lower(),
            "escape",
            "click",
            "right click",
            "pause",
            "resume",
            "and",
        }
        grid_entries.update(NUMBER_WORDS.keys())
        grid_entries.update(SCALE_WORDS)
        rec = self.vosk_engine.build_grammar_recognizer(grid_entries)
        with self._state_lock:
            self._grid_rec = rec

    async def _rebuild_dictation_grammar(self) -> None:
        if self.vosk_engine is None:
            return
        mapping = self._build_dictation_control_map()
        words = {w for phrase in mapping.keys() for w in phrase.split() if w}
        rec = self.vosk_engine.build_grammar_recognizer(words)
        with self._state_lock:
            self._dictation_phrase_to_action = mapping
            self._dictation_ctrl_rec = rec

    async def _rebuild_command_grammar(self) -> None:
        if self.vosk_engine is None:
            return
        triggers = build_triggers_from_config(self._config)
        action_map = await load_action_map(self._storage)
        marks_data = await self._storage.read(model_type=MarksData)

        all_phrases: set[str] = set()
        all_phrases.update(SYSTEM_CONTROL_PHRASES)
        all_phrases.update(
            {
                triggers.dictation_start_trigger,
                triggers.dictation_type_trigger,
                triggers.dictation_smart_trigger,
                triggers.dictation_visual_trigger,
                triggers.dictation_amend_trigger,
            }
        )
        if self._dictation_paused:
            all_phrases.add(triggers.dictation_stop_trigger)
            all_phrases.add(triggers.dictation_pause_trigger)

        all_phrases.add(triggers.mark_create_prefix)
        all_phrases.update(triggers.mark_visualize_phrases)
        all_phrases.update(triggers.mark_reset_phrases)
        all_phrases.update(triggers.mark_cancel_visualize_phrases)
        for label in marks_data.marks.keys():
            norm = label.lower().strip()
            if norm:
                all_phrases.add(norm)
                all_phrases.add(f"{triggers.mark_delete_prefix} {norm}")

        grid_show = {triggers.grid_show_phrase, triggers.grid_hover_phrase, triggers.grid_drag_phrase}
        all_phrases.update(grid_show)
        all_phrases.update(action_map.keys())

        prefixes = compute_strict_prefixes(all_phrases)
        repeatable = {key for key, spec in action_map.items() if spec.supports_repeat} | grid_show
        fast_highway = frozenset(
            p for p in all_phrases if p not in prefixes and p not in repeatable and p != triggers.mark_create_prefix
        )

        # Build a phrase-based bigram grammar (NOT a flat word bag) so Kaldi prefers
        # real multi-word command transitions ("left desk", "blue ask", "save all")
        # over bogus unigram combinations ("ask left desk", "all terminal").
        grammar_entries: set[str] = set(all_phrases)
        grammar_entries.update(NUMBER_WORDS.keys())
        grammar_entries.update(SCALE_WORDS)
        grammar_entries.add("and")
        rec = self.vosk_engine.build_grammar_recognizer(grammar_entries)

        with self._state_lock:
            self._cmd_rec = rec
            self._fast_highway = fast_highway
            self._create_mark_prefix = triggers.mark_create_prefix

    def _enqueue_work(self, item: _WorkItem) -> None:
        try:
            self._work_queue.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self._work_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._work_queue.put_nowait(item)
        except queue.Full:
            pass

    def _handle_segmented_chunk(self, event: SegmentedAudioChunkEvent) -> None:
        """Non-blocking bus handler: feed live speech chunks to the Vosk worker thread."""
        if not event.in_utterance and event.closed_utterance_id is None:
            return
        if self.vosk_engine is None:
            return
        item: _StreamChunkItem = ("stream", event.pcm_bytes, event.in_utterance, event.closed_utterance_id)
        if self._worker is None or not self._worker.is_alive():
            self._process_stream_chunk_sync(event.pcm_bytes, event.in_utterance, event.closed_utterance_id)
            return
        self._enqueue_work(item)

    def _handle_command_audio_segment(self, event: CommandAudioSegmentReadyEvent) -> None:
        """Non-blocking bus handler: queue final utterance clip for fallback/ambiguous decode."""
        if self.vosk_engine is None:
            return
        item: _SegmentReadyItem = ("ready", event.audio_bytes, event.sample_rate, event.utterance_id)
        if self._worker is None or not self._worker.is_alive():
            self._process_segment_ready_sync(event.audio_bytes, event.sample_rate, event.utterance_id)
            return
        self._enqueue_work(item)

    def _worker_loop(self) -> None:
        while True:
            try:
                first = self._work_queue.get(timeout=WORKER_POLL_TIMEOUT_SEC)
            except queue.Empty:
                continue
            if first is None:
                return

            items: list[_WorkItem] = [first]
            saw_sentinel = False
            while True:
                try:
                    nxt = self._work_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    saw_sentinel = True
                    break
                items.append(nxt)

            try:
                for item in items:
                    if item[0] == "stream":
                        _, pcm, in_utt, closed_id = item  # type: ignore[misc]
                        self._process_stream_chunk_sync(pcm, in_utt, closed_id)
                    elif item[0] == "ready":
                        _, pcm, sr, utt_id = item  # type: ignore[misc]
                        self._process_segment_ready_sync(pcm, sr, utt_id)
            except Exception:
                logger.exception("Vosk worker error")

            if saw_sentinel:
                return

    def _emit_event(self, event: object) -> None:
        loop = self._loop
        if loop is not None and loop.is_running():
            schedule_on_loop_callback(loop, self.event_bus.submit, event)
        else:
            self.event_bus.submit(event)  # type: ignore[arg-type]

    def _process_stream_chunk_sync(self, pcm_bytes: bytes, in_utterance: bool, closed_utterance_id: Optional[int]) -> None:
        """Stream live chunks for Command Mode fast-highway ONLY.

        Dictation control words are NEVER matched on unstable ``PartialResult()`` guesses;
        they are matched strictly on finalized whole utterances in ``_process_segment_ready_sync``
        using the unconstrained recognizer so ordinary dictation can never be forced into a modifier.
        """
        if not pcm_bytes:
            return
        with self._state_lock:
            dictation = self._dictation_active
            paused = self._system_paused
            grid_max = self._grid_max_cell_count
            rec = (
                self._paused_rec
                if paused
                else (self._grid_rec if (grid_max is not None and self._grid_rec is not None) else self._cmd_rec)
            )
            fast_highway = self._fast_highway

        if dictation or rec is None:
            return

        if not self._in_stream_utterance and in_utterance:
            rec.Reset()
            self._utterance_dispatched = False
            self._last_partial = ""
            self._partial_stable_count = 0
            self._in_stream_utterance = True

        if not self._utterance_dispatched:
            t0 = time.perf_counter()
            if rec.AcceptWaveform(pcm_bytes):
                raw = json.loads(rec.Result()).get("text", "")
                is_final = True
            else:
                raw = json.loads(rec.PartialResult()).get("partial", "")
                is_final = False
            candidate = clean_vosk_text(raw)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            if is_final:
                self._last_partial = ""
                self._partial_stable_count = 0
            elif candidate and candidate == self._last_partial:
                self._partial_stable_count += 1
            else:
                self._last_partial = candidate
                self._partial_stable_count = 1 if candidate else 0

            stable_enough = is_final or self._partial_stable_count >= 2
            if candidate and stable_enough:
                if paused:
                    if candidate == "resume":
                        self._utterance_dispatched = True
                        rec.Reset()
                        logger.info("[CMD-HIGHWAY] paused -> 'resume' (%.1f ms)", elapsed_ms)
                        self._emit_event(
                            CommandTextRecognizedEvent(
                                text="resume", processing_time_ms=elapsed_ms, engine="vosk-grammar", mode="command"
                            )
                        )
                elif candidate in fast_highway:
                    self._utterance_dispatched = True
                    rec.Reset()
                    logger.info("[CMD-HIGHWAY] %r (%.1f ms)", candidate, elapsed_ms)
                    self._emit_event(
                        CommandTextRecognizedEvent(
                            text=candidate, processing_time_ms=elapsed_ms, engine="vosk-highway", mode="command"
                        )
                    )
                elif grid_max is not None:
                    # Smart instant finish: if no extra digit can fit in the grid (n * 10 > grid_max), execute immediately.
                    num = parse_number(text=candidate, min_value=1, max_value=grid_max)
                    if num is not None and num * 10 > grid_max:
                        self._utterance_dispatched = True
                        rec.Reset()
                        logger.info(
                            "[CMD-HIGHWAY] grid final digit %r -> %d (max=%d, %.1f ms)", candidate, num, grid_max, elapsed_ms
                        )
                        self._emit_event(
                            CommandTextRecognizedEvent(
                                text=candidate, processing_time_ms=elapsed_ms, engine="vosk-grid-fast", mode="command"
                            )
                        )

        if closed_utterance_id is not None:
            if self._utterance_dispatched:
                self._last_dispatched_utterance_id = closed_utterance_id
            self._in_stream_utterance = False
            self._utterance_dispatched = False
            self._last_partial = ""
            self._partial_stable_count = 0
            rec.Reset()

    def _process_segment_ready_sync(self, audio_bytes: bytes, sample_rate: int, utterance_id: int) -> None:
        # Skip if fast highway already executed this utterance.
        if utterance_id > 0 and utterance_id == self._last_dispatched_utterance_id:
            return
        if not audio_bytes:
            return

        with self._state_lock:
            engine = self.vosk_engine
            dictation = self._dictation_active
            paused = self._system_paused
            grid_max = self._grid_max_cell_count
            rec = (
                self._paused_rec
                if paused
                else (self._grid_rec if (grid_max is not None and self._grid_rec is not None) else self._cmd_rec)
            )
            dict_map = self._dictation_phrase_to_action
            mark_prefix = self._create_mark_prefix

        if engine is None:
            return

        t0 = time.perf_counter()
        if dictation:
            # Use the UNCONSTRAINED recognizer during dictation so ordinary speech is NEVER forced
            # into a small modifier/stop FST grammar. Only exact matches trigger control actions.
            text = clean_vosk_text(engine.recognize_sync(audio_bytes, sample_rate))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not text:
                return
            action = dict_map.get(text)
            if action is not None:
                logger.info("[DICT-CTRL] %r -> action=%s (%.1f ms)", text, action, elapsed_ms)
                self._emit_event(DictationControlEvent(action=action, phrase=text))
            else:
                logger.debug("[DICT-CTRL-SKIP] %r (%.1f ms)", text, elapsed_ms)
            return

        # While the grid is visible, use Vosk's full unconstrained English LM (not a flat grammar FST)
        # so spoken numbers ("eight hundred ninety", "four hundred and eighty six") get real LM probabilities.
        if not paused and grid_max is not None:
            raw_text = engine.recognize_sync(audio_bytes, sample_rate)
            text = collapse_duplicate_word(clean_vosk_text(raw_text))
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if not text:
                return
            is_grid_cmd = text in {"escape", "click", "right click", "pause", "resume", "go", "hover", "move"}
            num = parse_number(text=text, min_value=1, max_value=grid_max)
            if not is_grid_cmd and num is None:
                logger.info("[CMD-GRID-SKIP] %r (not valid cmd or 1..%d, %.1f ms)", text, grid_max, elapsed_ms)
                return
            if utterance_id > 0:
                self._last_dispatched_utterance_id = utterance_id
            logger.info("[CMD-GRID] %r (%.1f ms)", text, elapsed_ms)
            self._emit_event(
                CommandTextRecognizedEvent(text=text, processing_time_ms=elapsed_ms, engine="vosk-grid", mode="command")
            )
            return

        if rec is None:
            return

        raw_text = engine.recognize_with_recognizer_sync(rec, audio_bytes)
        text = collapse_duplicate_word(clean_vosk_text(raw_text))

        # Open-vocabulary fallback for "mark <label>" when grammar FST emits [unk].
        if not paused and raw_text.startswith(f"{mark_prefix} ") and "[unk]" in raw_text:
            open_text = clean_vosk_text(engine.recognize_sync(audio_bytes, sample_rate))
            if open_text:
                text = open_text

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if not text:
            return

        if paused and text != "resume":
            return

        if utterance_id > 0:
            self._last_dispatched_utterance_id = utterance_id
        logger.info("[CMD-FINAL] %r (raw=%r, %.1f ms)", text, raw_text, elapsed_ms)
        self._emit_event(
            CommandTextRecognizedEvent(text=text, processing_time_ms=elapsed_ms, engine="vosk-grammar", mode="command")
        )

    async def _handle_grid_state(self, event: GridStateEvent) -> None:
        with self._state_lock:
            if event.state == "visible":
                cfg = event.config or {}
                rows = cfg.get("rows")
                cols = cfg.get("cols")
                num_rects = cfg.get("num_rects")
                if isinstance(num_rects, int) and num_rects > 0:
                    self._grid_max_cell_count = num_rects
                elif isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0:
                    self._grid_max_cell_count = rows * cols
                else:
                    self._grid_max_cell_count = self._config.grid.default_rect_count
            elif event.state == "hidden":
                self._grid_max_cell_count = None

    async def _handle_dictation_mode_change(self, event: DictationModeDisableOthersEvent) -> None:
        with self._state_lock:
            self._dictation_active = event.dictation_mode_active
            self._in_stream_utterance = False
            self._utterance_dispatched = False
            if self._cmd_rec is not None:
                self._cmd_rec.Reset()
            if self._dictation_ctrl_rec is not None:
                self._dictation_ctrl_rec.Reset()

    async def _handle_dictation_paused(self, event: DictationPausedStateEvent) -> None:
        if self._dictation_paused != event.is_paused:
            self._dictation_paused = event.is_paused
            await self._rebuild_command_grammar()

    async def _handle_system_control(self, event: SystemControlCommandParsedEvent) -> None:
        with self._state_lock:
            if isinstance(event.command, PauseCommand):
                self._system_paused = True
            elif isinstance(event.command, ResumeCommand):
                self._system_paused = False
            self._in_stream_utterance = False
            self._utterance_dispatched = False

    async def _handle_vocabulary_changed(self, _: object) -> None:
        await self._rebuild_command_grammar()

    async def _handle_settings_changed(self, _: SettingsChangedEvent) -> None:
        await self._rebuild_grid_grammar()
        await self._rebuild_dictation_grammar()
        await self._rebuild_command_grammar()

    async def shutdown(self) -> None:
        self._stop_worker()
        with self._state_lock:
            self._cmd_rec = None
            self._grid_rec = None
            self._paused_rec = None
            self._dictation_ctrl_rec = None
        if self.vosk_engine is not None:
            await self.vosk_engine.shutdown()
            self.vosk_engine = None
        gc.collect()
        await super().shutdown()
