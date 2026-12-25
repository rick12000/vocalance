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
WORKER_STOP_ENQUEUE_TIMEOUT_SEC = 1.0
WORK_QUEUE_MAXSIZE = 256
MIN_PARTIAL_STABILITY_COUNT = 2
MS_PER_SECOND = 1000.0
GRID_CONTROL_PHRASES: frozenset[str] = frozenset({"escape", "click", "right click", "pause", "resume", "go", "hover", "move"})

StreamChunkItem = tuple[str, bytes, bool, Optional[int]]
SegmentReadyItem = tuple[str, bytes, int, int]
WorkItem = Union[StreamChunkItem, SegmentReadyItem]


def compute_strict_prefixes(phrases: Iterable[str]) -> frozenset[str]:
    """Return every phrase that is a strict word-prefix of at least one other phrase."""
    normalized = {" ".join(phrase.lower().strip().split()) for phrase in phrases if phrase and phrase.strip()}
    prefixes: set[str] = set()
    for phrase in normalized:
        words = phrase.split()
        for split_idx in range(1, len(words)):
            candidate = " ".join(words[:split_idx])
            if candidate in normalized:
                prefixes.add(candidate)
    return frozenset(prefixes)


def clean_vosk_text(raw: str) -> str:
    """Strip Kaldi ``[unk]`` tokens and normalize whitespace."""
    if not raw:
        return ""
    return " ".join(token for token in raw.lower().split() if token != "[unk]").strip()


def collapse_duplicate_word(text: str) -> str:
    """Collapse an accidental stuttered repeat of the same word (e.g. 'click click' -> 'click')."""
    words = text.split()
    if len(words) >= 2 and len(set(words)) == 1:
        return words[0]
    return text


def build_dictation_control_map(config: GlobalAppConfig) -> dict[str, DictationControlAction]:
    """Build canonical phrase-to-action mapping for active dictation controls."""
    dictation_cfg = config.dictation
    mapping: dict[str, DictationControlAction] = {
        " ".join(dictation_cfg.stop_trigger.lower().split()): "stop",
        " ".join(dictation_cfg.pause_trigger.lower().split()): "pause",
    }
    for modifier in get_args(DictationModifierId):
        phrase = " ".join(getattr(dictation_cfg, f"modifier_{modifier}_phrase").lower().split())
        if phrase:
            mapping[phrase] = modifier
    return mapping


class CommandSpeechService(Service):
    """Grammar-constrained Vosk with fast-highway dispatch, full-LM grid mode, and parallel dictation control."""

    def __init__(
        self,
        event_bus: EventBus,
        config: GlobalAppConfig,
        storage: StorageService,
    ) -> None:
        super().__init__(event_bus)
        self.config = config
        self.storage = storage

        self.vosk_engine: Optional[VoskEngine] = None
        self.cmd_rec: Optional[vosk.KaldiRecognizer] = None
        self.grid_rec: Optional[vosk.KaldiRecognizer] = None
        self.paused_rec: Optional[vosk.KaldiRecognizer] = None

        self.fast_highway: frozenset[str] = frozenset()
        self.dictation_phrase_to_action: dict[str, DictationControlAction] = build_dictation_control_map(config)
        self.create_mark_prefix: str = config.mark.triggers.create_mark.lower().strip()

        self.state_lock = threading.Lock()
        self.work_queue: queue.Queue[Optional[WorkItem]] = queue.Queue(maxsize=WORK_QUEUE_MAXSIZE)
        self.worker: Optional[threading.Thread] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None

        self.dictation_active: bool = False
        self.dictation_paused: bool = False
        self.system_paused: bool = False
        self.grid_max_cell_count: Optional[int] = None

        self.utterance_dispatched: bool = False
        self.last_dispatched_utterance_id: int = -1
        self.in_stream_utterance: bool = False
        self.last_partial: str = ""
        self.partial_stable_count: int = 0

        self.subscribe(SegmentedAudioChunkEvent, self.handle_segmented_chunk)
        self.subscribe(CommandAudioSegmentReadyEvent, self.handle_command_audio_segment)
        self.subscribe(DictationModeDisableOthersEvent, self.handle_dictation_mode_change)
        self.subscribe(DictationPausedStateEvent, self.handle_dictation_paused)
        self.subscribe(SystemControlCommandParsedEvent, self.handle_system_control)
        self.subscribe(GridStateEvent, self.handle_grid_state)
        self.subscribe(CommandMappingsUpdatedEvent, self.handle_vocabulary_changed)
        self.subscribe(MarksChangedEventData, self.handle_vocabulary_changed)
        self.subscribe(SettingsChangedEvent, self.handle_settings_changed)

    async def initialize(self) -> bool:
        """Load Vosk on a daemon worker thread, compile grammars, and start the worker."""
        self.loop = asyncio.get_running_loop()
        cfg = self.config

        def load_vosk() -> VoskEngine:
            return VoskEngine(
                model_path=cfg.asset_paths.get_vosk_model_path(),
                sample_rate=cfg.stt.sample_rate,
                config=cfg,
            )

        self.vosk_engine = await run_blocking(load_vosk, name="vosk-load")
        self.paused_rec = self.vosk_engine.build_grammar_recognizer(words=["resume"])
        await self.rebuild_grid_grammar()
        await self.rebuild_command_grammar()
        self.start_worker()
        logger.info("CommandSpeechService (grammar Vosk + fast highway) initialized")
        return True

    def start_worker(self) -> None:
        if self.worker is not None and self.worker.is_alive():
            return
        self.worker = threading.Thread(target=self.worker_loop, name="vosk-worker", daemon=True)
        self.worker.start()

    def stop_worker(self) -> None:
        worker = self.worker
        if worker is None:
            return
        self.worker = None
        try:
            self.work_queue.put(None, timeout=WORKER_STOP_ENQUEUE_TIMEOUT_SEC)
        except queue.Full:
            pass
        if worker.is_alive():
            worker.join(timeout=WORKER_STOP_TIMEOUT_SEC)

    async def rebuild_grid_grammar(self) -> None:
        if self.vosk_engine is None:
            return
        grid_cfg = self.config.grid
        grid_entries: set[str] = {
            grid_cfg.show_grid_phrase.lower(),
            grid_cfg.hover_grid_phrase.lower(),
            grid_cfg.drag_grid_phrase.lower(),
            *GRID_CONTROL_PHRASES,
            "and",
        }
        grid_entries.update(NUMBER_WORDS.keys())
        grid_entries.update(SCALE_WORDS)
        recognizer = self.vosk_engine.build_grammar_recognizer(words=grid_entries)
        with self.state_lock:
            self.grid_rec = recognizer

    async def rebuild_command_grammar(self) -> None:
        if self.vosk_engine is None:
            return
        triggers = build_triggers_from_config(self.config)
        action_map = await load_action_map(self.storage)
        marks_data = await self.storage.read(model_type=MarksData)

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
        if self.dictation_paused:
            all_phrases.add(triggers.dictation_stop_trigger)
            all_phrases.add(triggers.dictation_pause_trigger)

        all_phrases.add(triggers.mark_create_prefix)
        all_phrases.update(triggers.mark_visualize_phrases)
        all_phrases.update(triggers.mark_reset_phrases)
        all_phrases.update(triggers.mark_cancel_visualize_phrases)
        for label in marks_data.marks.keys():
            normalized_label = label.lower().strip()
            if normalized_label:
                all_phrases.add(normalized_label)
                all_phrases.add(f"{triggers.mark_delete_prefix} {normalized_label}")

        grid_show = {triggers.grid_show_phrase, triggers.grid_hover_phrase, triggers.grid_drag_phrase}
        all_phrases.update(grid_show)
        all_phrases.update(action_map.keys())

        prefixes = compute_strict_prefixes(all_phrases)
        repeatable = {key for key, spec in action_map.items() if spec.supports_repeat} | grid_show
        fast_highway = frozenset(
            phrase
            for phrase in all_phrases
            if phrase not in prefixes and phrase not in repeatable and phrase != triggers.mark_create_prefix
        )

        # Phrase-based bigram grammar preserves real multi-word command transitions.
        grammar_entries: set[str] = set(all_phrases)
        grammar_entries.update(NUMBER_WORDS.keys())
        grammar_entries.update(SCALE_WORDS)
        grammar_entries.add("and")
        recognizer = self.vosk_engine.build_grammar_recognizer(words=grammar_entries)

        with self.state_lock:
            self.cmd_rec = recognizer
            self.fast_highway = fast_highway
            self.create_mark_prefix = triggers.mark_create_prefix

    def enqueue_work(self, item: WorkItem) -> None:
        try:
            self.work_queue.put_nowait(item)
            return
        except queue.Full:
            pass
        try:
            self.work_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self.work_queue.put_nowait(item)
        except queue.Full:
            pass

    def select_recognizer(
        self,
        paused: bool,
        grid_max: Optional[int],
    ) -> Optional[vosk.KaldiRecognizer]:
        if paused:
            return self.paused_rec
        if grid_max is not None and self.grid_rec is not None:
            return self.grid_rec
        return self.cmd_rec

    def reset_stream_state(self) -> None:
        self.in_stream_utterance = False
        self.utterance_dispatched = False
        self.last_partial = ""
        self.partial_stable_count = 0

    def handle_segmented_chunk(self, event: SegmentedAudioChunkEvent) -> None:
        """Non-blocking bus handler: feed live speech chunks to the Vosk worker thread."""
        if (not event.in_utterance and event.closed_utterance_id is None) or self.vosk_engine is None:
            return
        if self.worker is None or not self.worker.is_alive():
            self.process_stream_chunk_sync(event.pcm_bytes, event.in_utterance, event.closed_utterance_id)
            return
        self.enqueue_work(("stream", event.pcm_bytes, event.in_utterance, event.closed_utterance_id))

    def handle_command_audio_segment(self, event: CommandAudioSegmentReadyEvent) -> None:
        """Non-blocking bus handler: queue final utterance clip for fallback/ambiguous decode."""
        if self.vosk_engine is None:
            return
        if self.worker is None or not self.worker.is_alive():
            self.process_segment_ready_sync(event.audio_bytes, event.sample_rate, event.utterance_id)
            return
        self.enqueue_work(("ready", event.audio_bytes, event.sample_rate, event.utterance_id))

    def worker_loop(self) -> None:
        while True:
            try:
                first = self.work_queue.get(timeout=WORKER_POLL_TIMEOUT_SEC)
            except queue.Empty:
                continue
            if first is None:
                return

            items: list[WorkItem] = [first]
            saw_sentinel = False
            while True:
                try:
                    nxt = self.work_queue.get_nowait()
                except queue.Empty:
                    break
                if nxt is None:
                    saw_sentinel = True
                    break
                items.append(nxt)

            try:
                for item in items:
                    if item[0] == "stream":
                        _, pcm_bytes, in_utterance, closed_id = item  # type: ignore[misc]
                        self.process_stream_chunk_sync(pcm_bytes, in_utterance, closed_id)
                    elif item[0] == "ready":
                        _, pcm_bytes, sample_rate, utterance_id = item  # type: ignore[misc]
                        self.process_segment_ready_sync(pcm_bytes, sample_rate, utterance_id)
            except Exception:
                logger.exception("Vosk worker error")

            if saw_sentinel:
                return

    def emit_event(self, event: object) -> None:
        loop = self.loop
        if loop is not None and loop.is_running():
            schedule_on_loop_callback(loop, self.event_bus.submit, event)
        else:
            self.event_bus.submit(event)  # type: ignore[arg-type]

    def process_stream_chunk_sync(
        self,
        pcm_bytes: bytes,
        in_utterance: bool,
        closed_utterance_id: Optional[int],
    ) -> None:
        """Stream live chunks for Command Mode fast-highway only."""
        if not pcm_bytes:
            return
        with self.state_lock:
            dictation = self.dictation_active
            paused = self.system_paused
            grid_max = self.grid_max_cell_count
            recognizer = self.select_recognizer(paused=paused, grid_max=grid_max)
            fast_highway = self.fast_highway

        if dictation or recognizer is None:
            return

        if not self.in_stream_utterance and in_utterance:
            recognizer.Reset()
            self.reset_stream_state()
            self.in_stream_utterance = True

        if not self.utterance_dispatched:
            start_time = time.perf_counter()
            if recognizer.AcceptWaveform(pcm_bytes):
                raw_text = json.loads(recognizer.Result()).get("text", "")
                is_final = True
            else:
                raw_text = json.loads(recognizer.PartialResult()).get("partial", "")
                is_final = False
            candidate = clean_vosk_text(raw_text)
            elapsed_ms = (time.perf_counter() - start_time) * MS_PER_SECOND

            if is_final:
                self.last_partial = ""
                self.partial_stable_count = 0
            elif candidate and candidate == self.last_partial:
                self.partial_stable_count += 1
            else:
                self.last_partial = candidate
                self.partial_stable_count = 1 if candidate else 0

            if candidate and (is_final or self.partial_stable_count >= MIN_PARTIAL_STABILITY_COUNT):
                self.maybe_dispatch_highway(
                    candidate=candidate,
                    paused=paused,
                    grid_max=grid_max,
                    fast_highway=fast_highway,
                    recognizer=recognizer,
                    elapsed_ms=elapsed_ms,
                )

        if closed_utterance_id is not None:
            if self.utterance_dispatched:
                self.last_dispatched_utterance_id = closed_utterance_id
            self.reset_stream_state()
            recognizer.Reset()

    def maybe_dispatch_highway(
        self,
        candidate: str,
        paused: bool,
        grid_max: Optional[int],
        fast_highway: frozenset[str],
        recognizer: vosk.KaldiRecognizer,
        elapsed_ms: float,
    ) -> None:
        if paused:
            if candidate == "resume":
                self.dispatch_command(text="resume", engine_name="vosk-grammar", elapsed_ms=elapsed_ms, recognizer=recognizer)
            return

        if candidate in fast_highway:
            logger.info("[CMD-HIGHWAY] %r (%.1f ms)", candidate, elapsed_ms)
            self.dispatch_command(text=candidate, engine_name="vosk-highway", elapsed_ms=elapsed_ms, recognizer=recognizer)
            return

        if grid_max is not None:
            number = parse_number(text=candidate, min_value=1, max_value=grid_max)
            if number is not None and number * 10 > grid_max:
                logger.info("[CMD-HIGHWAY] grid final digit %r -> %d (max=%d, %.1f ms)", candidate, number, grid_max, elapsed_ms)
                self.dispatch_command(text=candidate, engine_name="vosk-grid-fast", elapsed_ms=elapsed_ms, recognizer=recognizer)

    def dispatch_command(
        self,
        text: str,
        engine_name: str,
        elapsed_ms: float,
        recognizer: vosk.KaldiRecognizer,
    ) -> None:
        self.utterance_dispatched = True
        recognizer.Reset()
        self.emit_event(CommandTextRecognizedEvent(text=text, processing_time_ms=elapsed_ms, engine=engine_name, mode="command"))

    def process_segment_ready_sync(self, audio_bytes: bytes, sample_rate: int, utterance_id: int) -> None:
        if (utterance_id > 0 and utterance_id == self.last_dispatched_utterance_id) or not audio_bytes:
            return

        with self.state_lock:
            engine = self.vosk_engine
            dictation = self.dictation_active
            paused = self.system_paused
            grid_max = self.grid_max_cell_count
            recognizer = self.select_recognizer(paused=paused, grid_max=grid_max)
            dict_map = self.dictation_phrase_to_action
            mark_prefix = self.create_mark_prefix

        if engine is None:
            return

        start_time = time.perf_counter()
        if dictation:
            text = clean_vosk_text(engine.recognize_sync(audio_bytes, sample_rate))
            elapsed_ms = (time.perf_counter() - start_time) * MS_PER_SECOND
            if not text:
                return
            action = dict_map.get(text)
            if action is not None:
                logger.info("[DICT-CTRL] %r -> action=%s (%.1f ms)", text, action, elapsed_ms)
                self.emit_event(DictationControlEvent(action=action, phrase=text))
            else:
                logger.debug("[DICT-CTRL-SKIP] %r (%.1f ms)", text, elapsed_ms)
            return

        if not paused and grid_max is not None:
            self.process_grid_segment(
                engine=engine,
                audio_bytes=audio_bytes,
                sample_rate=sample_rate,
                grid_max=grid_max,
                utterance_id=utterance_id,
                start_time=start_time,
            )
            return

        if recognizer is None:
            return

        raw_text = engine.recognize_with_recognizer_sync(recognizer=recognizer, audio_bytes=audio_bytes)
        text = collapse_duplicate_word(clean_vosk_text(raw_text))

        if not paused and raw_text.startswith(f"{mark_prefix} ") and "[unk]" in raw_text:
            open_text = clean_vosk_text(engine.recognize_sync(audio_bytes, sample_rate))
            if open_text:
                text = open_text

        elapsed_ms = (time.perf_counter() - start_time) * MS_PER_SECOND
        if not text or (paused and text != "resume"):
            return

        if utterance_id > 0:
            self.last_dispatched_utterance_id = utterance_id
        logger.info("[CMD-FINAL] %r (raw=%r, %.1f ms)", text, raw_text, elapsed_ms)
        self.emit_event(
            CommandTextRecognizedEvent(text=text, processing_time_ms=elapsed_ms, engine="vosk-grammar", mode="command")
        )

    def process_grid_segment(
        self,
        engine: VoskEngine,
        audio_bytes: bytes,
        sample_rate: int,
        grid_max: int,
        utterance_id: int,
        start_time: float,
    ) -> None:
        """Decode grid utterances with Vosk's full English LM and validate range."""
        raw_text = engine.recognize_sync(audio_bytes, sample_rate)
        text = collapse_duplicate_word(clean_vosk_text(raw_text))
        elapsed_ms = (time.perf_counter() - start_time) * MS_PER_SECOND
        if not text:
            return
        number = parse_number(text=text, min_value=1, max_value=grid_max)
        if text not in GRID_CONTROL_PHRASES and number is None:
            logger.info("[CMD-GRID-SKIP] %r (not valid cmd or 1..%d, %.1f ms)", text, grid_max, elapsed_ms)
            return
        if utterance_id > 0:
            self.last_dispatched_utterance_id = utterance_id
        logger.info("[CMD-GRID] %r (%.1f ms)", text, elapsed_ms)
        self.emit_event(CommandTextRecognizedEvent(text=text, processing_time_ms=elapsed_ms, engine="vosk-grid", mode="command"))

    async def handle_grid_state(self, event: GridStateEvent) -> None:
        with self.state_lock:
            if event.state == "visible":
                cfg = event.config or {}
                rows = cfg.get("rows")
                cols = cfg.get("cols")
                num_rects = cfg.get("num_rects")
                if isinstance(num_rects, int) and num_rects > 0:
                    self.grid_max_cell_count = num_rects
                elif isinstance(rows, int) and isinstance(cols, int) and rows > 0 and cols > 0:
                    self.grid_max_cell_count = rows * cols
                else:
                    self.grid_max_cell_count = self.config.grid.default_rect_count
            elif event.state == "hidden":
                self.grid_max_cell_count = None

    async def handle_dictation_mode_change(self, event: DictationModeDisableOthersEvent) -> None:
        with self.state_lock:
            self.dictation_active = event.dictation_mode_active
            self.reset_stream_state()
            if self.cmd_rec is not None:
                self.cmd_rec.Reset()

    async def handle_dictation_paused(self, event: DictationPausedStateEvent) -> None:
        if self.dictation_paused != event.is_paused:
            self.dictation_paused = event.is_paused
            await self.rebuild_command_grammar()

    async def handle_system_control(self, event: SystemControlCommandParsedEvent) -> None:
        with self.state_lock:
            if isinstance(event.command, PauseCommand):
                self.system_paused = True
            elif isinstance(event.command, ResumeCommand):
                self.system_paused = False
            self.reset_stream_state()

    async def handle_vocabulary_changed(self, _: object) -> None:
        await self.rebuild_command_grammar()

    async def handle_settings_changed(self, _: SettingsChangedEvent) -> None:
        self.dictation_phrase_to_action = build_dictation_control_map(self.config)
        await self.rebuild_grid_grammar()
        await self.rebuild_command_grammar()

    async def shutdown(self) -> None:
        self.stop_worker()
        with self.state_lock:
            self.cmd_rec = None
            self.grid_rec = None
            self.paused_rec = None
        if self.vosk_engine is not None:
            await self.vosk_engine.shutdown()
            self.vosk_engine = None
        gc.collect()
        await super().shutdown()
