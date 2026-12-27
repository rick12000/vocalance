from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
import uuid
from typing import TYPE_CHECKING, Optional

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.config.command_types import (
    DictationAmendStartCommand,
    DictationPauseToggleCommand,
    DictationSmartStartCommand,
    DictationStartCommand,
    DictationStopCommand,
    DictationTypeCommand,
)
from vocalance.app.event_bus import EventBus
from vocalance.app.events.command_events import DictationCommandParsedEvent
from vocalance.app.events.core_events import AudioChunkCapturedEvent
from vocalance.app.events.dictation_events import (
    DictationControlEvent,
    DictationModeDisableOthersEvent,
    DictationModifierId,
    DictationModifierStateChangedEvent,
    DictationPausedStateEvent,
    DictationSessionEvent,
    DictationStatusChangedEvent,
    DictationStopWordDetectedEvent,
    LLMProcessingCompletedEvent,
    LLMProcessingFailedEvent,
    LLMProcessingReadyEvent,
    LLMProcessingStartedEvent,
)
from vocalance.app.lifecycle.cancellation import CancellationToken
from vocalance.app.lifecycle.lifecycle import AppLifecycle
from vocalance.app.lifecycle.worker import run_blocking
from vocalance.app.services.activity_tracker import ActivityTracker
from vocalance.app.services.base_service import Service
from vocalance.app.services.capture.vad import AdaptiveVADThreshold, AudioProcessor
from vocalance.app.services.dictation_flow.dictation_alias_service import DictationAliasService
from vocalance.app.services.dictation_flow.hotword_service import DictationHotwordService
from vocalance.app.services.dictation_flow.postprocess.control_word_filter import (
    active_dictation_control_phrases,
    strip_control_words,
)
from vocalance.app.services.dictation_flow.postprocess.coordinator_segment_filters import (
    is_isolated_stt_noise_fragment,
)
from vocalance.app.services.dictation_flow.postprocess.modifier_postprocess import modifier_display_label
from vocalance.app.services.dictation_flow.postprocess.postprocess_pipeline import apply_dictation_postprocess
from vocalance.app.services.dictation_flow.postprocess.segment_text import remove_formatting
from vocalance.app.services.dictation_flow.skill_service import DictationSkillService
from vocalance.app.services.dictation_flow.span_transcript import Span, render_spans
from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import (
    AudioSpan,
    SessionAudioBuffer,
    join_transcript_segments,
)
from vocalance.app.services.dictation_flow.speech_recognition.background_predecoder import BackgroundChunkPredecoder
from vocalance.app.services.dictation_flow.speech_recognition.parakeet_engine import ParakeetEngine
from vocalance.app.services.dictation_flow.text_input_service import DictationTextInput
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState, LLMSession
from vocalance.app.services.keyboard_input_service import KeyboardInputService
from vocalance.app.services.storage.storage_service import StorageService
from vocalance.app.utils.llm_dep_check import llm_deps_available

if TYPE_CHECKING:
    from vocalance.app.services.dictation_flow.llm.agentic_prompt_service import AgenticPromptService

DICTATION_MODES: tuple[DictationMode, ...] = (
    DictationMode.TYPE,
    DictationMode.SMART,
    DictationMode.HIDDEN,
    DictationMode.AMEND,
)

PASTE_ONCE_MODES: tuple[DictationMode, ...] = (
    DictationMode.HIDDEN,
    DictationMode.TYPE,
)

LLM_MODES: tuple[DictationMode, ...] = (DictationMode.SMART, DictationMode.AMEND)

VALID_DICTATION_STATE_TRANSITIONS: dict[DictationState, frozenset[DictationState]] = {
    DictationState.IDLE: frozenset({DictationState.RECORDING, DictationState.SHUTTING_DOWN}),
    DictationState.RECORDING: frozenset(
        {DictationState.PAUSED, DictationState.TRANSCRIBING, DictationState.IDLE, DictationState.SHUTTING_DOWN}
    ),
    DictationState.PAUSED: frozenset(
        {DictationState.RECORDING, DictationState.TRANSCRIBING, DictationState.IDLE, DictationState.SHUTTING_DOWN}
    ),
    DictationState.TRANSCRIBING: frozenset({DictationState.PROCESSING_LLM, DictationState.IDLE, DictationState.SHUTTING_DOWN}),
    DictationState.PROCESSING_LLM: frozenset({DictationState.IDLE, DictationState.SHUTTING_DOWN}),
    DictationState.SHUTTING_DOWN: frozenset(),
}

logger = logging.getLogger(__name__)
PAUSE_TOGGLE_COOLDOWN_SEC = 0.6
DEFAULT_SPEECH_MULTIPLIER = 4.0
DEFAULT_SILENCE_MULTIPLIER = 2.0


def substitute_alias_placeholders(text: str, alias_map: dict[str, str]) -> str:
    out = text
    for placeholder, alias_text in alias_map.items():
        pattern = re.compile(re.escape(placeholder), re.IGNORECASE)
        out = pattern.sub(lambda m, rep=alias_text: rep, out)
    return out


class DictationSegmentPipeline:
    def __init__(self, alias_service: DictationAliasService) -> None:
        self.alias_service = alias_service

    def prepare(self, raw_text: str, span: Span, preceding_text: str) -> str:
        cleaned = raw_text.strip()
        if not cleaned or is_isolated_stt_noise_fragment(cleaned):
            return ""

        text_with_placeholders, alias_map = self.alias_service.extract_aliases(cleaned)

        with_subs = substitute_alias_placeholders(text_with_placeholders, alias_map)

        if is_isolated_stt_noise_fragment(with_subs):
            return ""

        processed = apply_dictation_postprocess(text_with_placeholders, span.modifiers, span.explicit_modifiers, preceding_text)

        return substitute_alias_placeholders(processed, alias_map)


class TypeSilenceTracker:
    """Audio-energy trailing-silence detector for ``TYPE`` mode auto-stop."""

    def __init__(
        self,
        sample_rate: int,
        speech_multiplier: float = DEFAULT_SPEECH_MULTIPLIER,
        silence_multiplier: float = DEFAULT_SILENCE_MULTIPLIER,
    ) -> None:
        self.processor = AudioProcessor(sample_rate=sample_rate, enable_normalization=False)
        self.gate = AdaptiveVADThreshold(
            speech_multiplier=speech_multiplier,
            silence_multiplier=silence_multiplier,
        )
        self.lock = threading.Lock()
        self.speech_detected = False
        self.last_speech_mono: Optional[float] = None

    def reset(self) -> None:
        with self.lock:
            self.processor.reset()
            self.speech_detected = False
            self.last_speech_mono = None

    def feed_pcm16(self, audio_bytes: bytes, now: Optional[float] = None) -> None:
        if not audio_bytes:
            return
        timestamp_mono = time.monotonic() if now is None else now
        _, energy = self.processor.process_chunk(audio_bytes)
        with self.lock:
            likely_speech = energy > self.gate.speech_threshold
            noise = self.processor.update_noise_floor(energy, likely_speech)
            if noise.is_stable:
                self.gate.update(noise.value)
            if self.gate.is_speech(energy):
                self.speech_detected = True
                self.last_speech_mono = timestamp_mono
            elif self.speech_detected and not self.gate.is_silence(energy):
                self.last_speech_mono = timestamp_mono

    def trailing_silence_seconds(self, now: Optional[float] = None) -> Optional[float]:
        with self.lock:
            if not self.speech_detected or self.last_speech_mono is None:
                return None
            timestamp_mono = time.monotonic() if now is None else now
            return max(0.0, timestamp_mono - self.last_speech_mono)

    def mark_active(self) -> None:
        with self.lock:
            if self.speech_detected:
                self.last_speech_mono = time.monotonic()


class DictationBatchASRController:
    """Buffers session audio with exact modifier spans, proactively pre-decodes
    paused chunks on a background worker, and batch-decodes the tail via ``ParakeetEngine``.
    """

    def __init__(self, coordinator: DictationCoordinator) -> None:
        self.coordinator = coordinator
        parakeet_cfg = coordinator.config.stt.parakeet
        self.buffer = SessionAudioBuffer(sample_rate=coordinator.config.stt.sample_rate)
        self.silence_tracker = TypeSilenceTracker(
            sample_rate=coordinator.config.stt.sample_rate,
            speech_multiplier=parakeet_cfg.type_silence_speech_multiplier,
            silence_multiplier=parakeet_cfg.type_silence_silence_multiplier,
        )
        self.predecoder = BackgroundChunkPredecoder(lambda: self.coordinator.asr_engine)

    def start_session(self, initial_modifiers: set[DictationModifierId]) -> None:
        self.buffer.reset(initial_modifiers)
        self.silence_tracker.reset()
        self.predecoder.start_session()

    def seal_ready_chunks(self) -> None:
        if self.coordinator.asr_engine is None:
            return
        cfg = self.coordinator.config.stt.parakeet
        for _ in range(4):
            ready = self.buffer.pop_ready_span(
                min_chunk_seconds=cfg.min_chunk_seconds,
                max_segment_seconds=cfg.max_segment_seconds,
                pause_window_ms=cfg.background_pause_window_ms,
                pause_rms_ratio=cfg.background_pause_rms_ratio,
                pause_min_rms=cfg.background_pause_min_rms,
                fallback_search_seconds=cfg.pause_search_seconds,
                fallback_pause_window_ms=cfg.pause_window_ms,
                fallback_energy_ratio=cfg.pause_energy_ratio,
                live_tail_guard_seconds=cfg.live_tail_guard_seconds,
                scan_interval_seconds=cfg.background_scan_interval_seconds,
            )
            if ready is None:
                break
            self.predecoder.submit(ready)

    def feed_audio(
        self,
        audio_bytes: bytes,
        sample_rate: int,
        track_silence: bool = False,
        timestamp: Optional[float] = None,
    ) -> None:
        self.buffer.append_pcm16(audio_bytes, sample_rate, timestamp=timestamp)
        if track_silence:
            self.silence_tracker.feed_pcm16(audio_bytes)
        if timestamp is not None:
            self.seal_ready_chunks()

    def start_span(self, modifiers: set[DictationModifierId], explicit_modifiers: set[DictationModifierId]) -> None:
        self.buffer.start_span(modifiers, explicit_modifiers)

    def excise_time_range(
        self,
        start_ts: float,
        end_ts: float,
        *,
        marker_at_cut: Optional[tuple[set[DictationModifierId], set[DictationModifierId]]] = None,
    ) -> int:
        return self.buffer.excise_time_range(start_ts, end_ts, marker_at_cut=marker_at_cut)

    def truncate_from(self, ts: float) -> int:
        return self.buffer.truncate_from(ts)

    def trailing_silence_seconds(self) -> Optional[float]:
        return self.silence_tracker.trailing_silence_seconds()

    def mark_active(self) -> None:
        self.silence_tracker.mark_active()

    def drain_spans(self) -> list[AudioSpan]:
        return self.buffer.drain_spans()

    async def drain_predecoded(self) -> list[tuple[AudioSpan, str]]:
        if not self.predecoder.has_pending_or_results():
            return []
        return await run_blocking(self.predecoder.drain_results, name="parakeet-predecode-drain")

    def discard_predecoded(self) -> None:
        self.predecoder.discard_session()

    def render_span_pairs(self, decoded_pairs: list[tuple[AudioSpan, str]]) -> str:
        """Merge contiguous chunks sharing the same modifier ``group_id`` and render spans."""
        transcript_spans: list[Span] = []
        last_group_id: Optional[int] = None
        group_texts: list[str] = []
        group_meta: Optional[AudioSpan] = None

        def flush_group() -> None:
            if group_meta is None or not group_texts:
                return
            joined = join_transcript_segments(group_texts)
            if joined:
                transcript_spans.append(
                    Span(
                        modifiers=set(group_meta.modifiers),
                        explicit_modifiers=set(group_meta.explicit_modifiers),
                        pieces=[joined],
                    )
                )

        for audio_span, text in decoded_pairs:
            if not text:
                continue
            if last_group_id is not None and audio_span.group_id != last_group_id:
                flush_group()
                group_texts = []
            last_group_id = audio_span.group_id
            group_meta = audio_span
            group_texts.append(text)
        flush_group()

        return render_spans(transcript_spans, self.coordinator.segment_pipeline.prepare)

    async def transcribe_span_pairs(self, spans: list[AudioSpan]) -> list[tuple[AudioSpan, str]]:
        engine = self.coordinator.asr_engine
        if not engine:
            logger.error("ParakeetEngine unavailable — cannot transcribe dictation")
            return []
        if not spans:
            return []
        return await run_blocking(engine.transcribe_spans, spans, name="parakeet-transcribe")

    async def transcribe_spans(self, spans: list[AudioSpan]) -> str:
        decoded_pairs = await self.transcribe_span_pairs(spans)
        return self.render_span_pairs(decoded_pairs)

    def shutdown(self) -> None:
        self.predecoder.shutdown()


class DictationLlmRuntime:
    def __init__(self, coordinator: DictationCoordinator) -> None:
        self.coordinator = coordinator

    async def handle_completed(self, llm_completion: LLMProcessingCompletedEvent) -> None:
        processed_text = llm_completion.processed_text

        if not self.coordinator.config.dictation.enable_dictation_formatting:
            processed_text = remove_formatting(text=processed_text, is_first_word_of_session=True)

        with self.coordinator.state_lock:
            session = self.coordinator.current_session

        await self.coordinator.text_service.input_text(text=processed_text, add_trailing_space=True)

        self.coordinator.activity_tracker.log_dictation(
            text=processed_text,
            mode=str(session.mode) if session else "smart",
            session_id=session.session_id if session else "",
            llm_enhanced=True,
            active_modifiers=set(session.active_modifiers) if session else set(),
        )

        await self.cleanup_session()

    async def handle_failed(self, llm_failure: LLMProcessingFailedEvent) -> None:
        logger.warning("LLM processing failed: %s", llm_failure.error_message)
        await self.cleanup_session()

    async def handle_ready(self, llm_ready: LLMProcessingReadyEvent) -> None:
        with self.coordinator.state_lock:
            pending = self.coordinator.pending_llm_session
            if not pending or pending.session_id != llm_ready.session_id:
                logger.warning("Received ready signal for unknown session %s", llm_ready.session_id)
                return

            self.coordinator.pending_llm_session = None

        self.coordinator.llm_processing_task = self.coordinator.lifecycle.spawn(
            self.start_processing(pending), name="llm-processing"
        )

    async def start_processing(self, llm_session: LLMSession) -> None:
        sid = llm_session.session_id
        prompt_steps = llm_session.prompt_steps or None
        hotwords = llm_session.hotwords or None
        if llm_session.clipboard_text is not None:
            await self.coordinator.llm_service.process_amend_streaming(
                llm_session.clipboard_text,
                llm_session.raw_text,
                stream_session_id=sid,
                hotwords=hotwords,
                skills=llm_session.skills or None,
            )
        else:
            await self.coordinator.llm_service.process_dictation_streaming(
                llm_session.raw_text,
                llm_session.agentic_prompt,
                stream_session_id=sid,
                prompt_steps=prompt_steps,
                hotwords=hotwords,
            )

    async def cleanup_session(self) -> None:
        with self.coordinator.state_lock:
            self.coordinator.current_session = None
            self.coordinator.pending_llm_session = None
            self.coordinator.llm_processing_task = None
            self.coordinator.amend_clipboard_snapshot = None
            self.coordinator.set_state(DictationState.IDLE)
        await self.coordinator.exit_dictation_ui(reset_modifiers=True)


class DictationCoordinator(Service):
    def __init__(
        self,
        event_bus: EventBus,
        config: GlobalAppConfig,
        storage: StorageService,
        gui_event_loop: asyncio.AbstractEventLoop,
        input_service: KeyboardInputService,
        lifecycle: AppLifecycle,
        activity_tracker: ActivityTracker,
        cancel_token: Optional[CancellationToken] = None,
    ) -> None:
        super().__init__(event_bus)
        self.config = config
        self.gui_event_loop = gui_event_loop
        self.input_service = input_service
        self.lifecycle = lifecycle
        self.cancel_token = cancel_token
        self.activity_tracker = activity_tracker

        self.state_lock = threading.RLock()

        self.current_state = DictationState.IDLE
        self.current_session: Optional[DictationSession] = None
        self.pending_llm_session: Optional[LLMSession] = None
        self.type_silence_task: Optional[asyncio.Task] = None
        self.finalize_task: Optional[asyncio.Task] = None
        self.llm_processing_task: Optional[asyncio.Task] = None

        self.asr_engine: Optional[ParakeetEngine] = None

        self.text_service = DictationTextInput(config=config.dictation, input_service=input_service)

        if llm_deps_available():
            from vocalance.app.services.dictation_flow.llm.agentic_prompt_service import AgenticPromptService
            from vocalance.app.services.dictation_flow.llm.llm_service import LLMService

            self.llm_service: Optional[LLMService] = LLMService(
                event_bus=event_bus, config=config, gui_event_loop=gui_event_loop, cancel_token=cancel_token
            )
            self.agentic_service: Optional[AgenticPromptService] = AgenticPromptService(
                event_bus=event_bus, config=config, storage=storage
            )
        else:
            self.llm_service = None
            self.agentic_service = None

        self.alias_service = DictationAliasService(event_bus=event_bus, storage=storage, event_loop=gui_event_loop)
        self.hotword_service = DictationHotwordService(
            event_bus=event_bus,
            storage=storage,
            event_loop=gui_event_loop,
        )
        self.skill_service = DictationSkillService(
            event_bus=event_bus,
            storage=storage,
            event_loop=gui_event_loop,
        )

        self.segment_pipeline = DictationSegmentPipeline(self.alias_service)
        self.control_phrases = active_dictation_control_phrases(config.dictation)
        self.terminal_triggers = (config.dictation.stop_trigger, config.dictation.pause_trigger)
        self.asr = DictationBatchASRController(self)
        self.llm_runtime = DictationLlmRuntime(self)

        self.amend_clipboard_snapshot: Optional[str] = None
        self.last_pause_toggle_mono: float = 0.0

        self.subscribe(LLMProcessingCompletedEvent, self.llm_runtime.handle_completed)
        self.subscribe(LLMProcessingFailedEvent, self.llm_runtime.handle_failed)
        self.subscribe(DictationCommandParsedEvent, self.handle_dictation_command)
        self.subscribe(LLMProcessingReadyEvent, self.llm_runtime.handle_ready)
        self.subscribe(AudioChunkCapturedEvent, self.handle_audio_chunk)
        self.subscribe(DictationControlEvent, self.handle_dictation_control)

    def handle_audio_chunk(self, event: AudioChunkCapturedEvent) -> None:
        with self.state_lock:
            if self.current_state != DictationState.RECORDING:
                return
            track_silence = self.current_session is not None and self.current_session.mode == DictationMode.TYPE
        self.asr.feed_audio(event.pcm_bytes, event.sample_rate, track_silence=track_silence, timestamp=event.timestamp)

    def allow_pause_toggle(self) -> bool:
        now = time.monotonic()
        if now - self.last_pause_toggle_mono < PAUSE_TOGGLE_COOLDOWN_SEC:
            return False
        self.last_pause_toggle_mono = now
        return True

    async def handle_dictation_control(self, event: DictationControlEvent) -> None:
        with self.state_lock:
            state = self.current_state
            mode = self.active_mode
        if event.action == "stop":
            if state not in (DictationState.RECORDING, DictationState.PAUSED):
                return
            await self.event_bus.publish(DictationStopWordDetectedEvent(mode=str(mode)))
            if state == DictationState.RECORDING and event.start_ts is not None:
                removed = self.asr.truncate_from(event.start_ts)
                logger.debug("Excised %d samples for spoken stop word %r", removed, event.phrase)
            await self.stop_session(run_in_background=True)
            return
        if event.action == "pause":
            if state not in (DictationState.RECORDING, DictationState.PAUSED):
                return
            if not self.allow_pause_toggle():
                return
            if state == DictationState.RECORDING:
                if event.start_ts is not None and event.end_ts is not None:
                    removed = self.asr.excise_time_range(event.start_ts, event.end_ts)
                    logger.debug("Excised %d samples for spoken pause word %r", removed, event.phrase)
                await self.pause_session()
            else:
                await self.unpause_session()
            return
        if state != DictationState.RECORDING:
            return
        cut_range = (event.start_ts, event.end_ts) if event.start_ts is not None and event.end_ts is not None else None
        await self.toggle_modifier(event.action, cut_range=cut_range)

    @property
    def active_mode(self) -> DictationMode:
        with self.state_lock:
            return self.current_session.mode if self.current_session else DictationMode.INACTIVE

    def is_active(self) -> bool:
        return self.active_mode != DictationMode.INACTIVE

    def set_state(self, new_state: DictationState) -> None:
        """Set ``current_state`` after validating transition (caller must hold ``state_lock``)."""
        old_state = self.current_state

        if new_state not in VALID_DICTATION_STATE_TRANSITIONS[old_state]:
            error_msg = f"Invalid state transition: {old_state} -> {new_state}"
            logger.error(error_msg)
            raise ValueError(error_msg)

        self.current_state = new_state

    async def initialize(self) -> bool:
        try:
            self.asr_engine = await run_blocking(ParakeetEngine, config=self.config, name="parakeet-load")
        except Exception:
            logger.exception("Failed to load ParakeetEngine")
            return False

        text_init_result = self.text_service.initialize()

        if self.llm_service is not None and self.agentic_service is not None:
            llm_init_result = self.llm_service.initialize()
            results = await asyncio.gather(
                self.agentic_service.initialize(),
                self.alias_service.initialize(),
                self.hotword_service.initialize(),
                self.skill_service.initialize(),
                return_exceptions=True,
            )
            results.append(text_init_result)
            results.append(llm_init_result)
        else:
            results = await asyncio.gather(
                self.alias_service.initialize(),
                self.hotword_service.initialize(),
                self.skill_service.initialize(),
                return_exceptions=True,
            )
            results.append(text_init_result)

        if any(isinstance(r, Exception) or not r for r in results):
            logger.error("Service initialization failed")
            return False

        return True

    @property
    def prompts(self) -> Optional[AgenticPromptService]:
        return self.agentic_service

    @property
    def aliases(self) -> DictationAliasService:
        return self.alias_service

    @property
    def hotwords(self) -> DictationHotwordService:
        return self.hotword_service

    @property
    def skills(self) -> DictationSkillService:
        return self.skill_service

    async def toggle_modifier(
        self,
        mid: DictationModifierId,
        cut_range: Optional[tuple[float, float]] = None,
    ) -> None:
        with self.state_lock:
            session = self.current_session
            if not session or self.current_state != DictationState.RECORDING:
                return
            current_mods = set(session.active_modifiers)
            explicit_mods = set(session.explicit_modifiers)

            casing_mods = {"upper", "capitals", "camel", "snake", "kebab", "diminish"}
            punct_mods = {"spelling", "strip"}

            if mid in current_mods:
                current_mods.remove(mid)
                if mid in explicit_mods:
                    explicit_mods.remove(mid)
            else:
                if mid in casing_mods:
                    current_mods -= casing_mods
                    explicit_mods -= casing_mods
                elif mid in punct_mods:
                    current_mods -= punct_mods
                    explicit_mods -= punct_mods
                current_mods.add(mid)
                explicit_mods.add(mid)

            label = ", ".join(modifier_display_label(m) for m in current_mods) if current_mods else ""
            active = bool(current_mods)

            self.current_session = session.model_copy(
                update={"active_modifiers": current_mods, "explicit_modifiers": explicit_mods}
            )
        if cut_range is not None:
            removed = self.asr.excise_time_range(
                cut_range[0],
                cut_range[1],
                marker_at_cut=(current_mods, explicit_mods),
            )
            logger.debug("Excised %d samples for spoken modifier %r", removed, mid)
        else:
            self.asr.start_span(current_mods, explicit_mods)
        await self.event_bus.publish(
            DictationModifierStateChangedEvent(active=active, active_modifiers=current_mods, display_label=label)
        )

    async def publish_modifier_cleared(self) -> None:
        await self.event_bus.publish(DictationModifierStateChangedEvent(active=False, active_modifiers=set(), display_label=""))

    async def pause_session(self) -> None:
        """Freeze audio buffering and re-enable command flow, preserving all session state."""
        session: Optional[DictationSession] = None
        with self.state_lock:
            if self.current_state != DictationState.RECORDING:
                logger.warning("Cannot pause — not in RECORDING state (current: %s)", self.current_state)
                return
            session = self.current_session
            if session is None:
                return
            self.set_state(DictationState.PAUSED)

        await self.event_bus.publish(DictationModeDisableOthersEvent(dictation_mode_active=False, dictation_mode="inactive"))
        await self.event_bus.publish(DictationPausedStateEvent(is_paused=True, mode=str(session.mode)))
        logger.info("Dictation session paused (mode=%s)", session.mode)

    async def unpause_session(self) -> None:
        """Resume audio buffering and re-suppress command flow, restoring the active session."""
        session: Optional[DictationSession] = None
        with self.state_lock:
            if self.current_state != DictationState.PAUSED:
                logger.warning("Cannot unpause — not in PAUSED state (current: %s)", self.current_state)
                return
            session = self.current_session
            if session is None:
                return
            self.set_state(DictationState.RECORDING)

        self.asr.mark_active()
        await self.event_bus.publish(DictationModeDisableOthersEvent(dictation_mode_active=True, dictation_mode=str(session.mode)))
        await self.event_bus.publish(DictationPausedStateEvent(is_paused=False, mode=str(session.mode)))
        logger.info("Dictation session unpaused (mode=%s)", session.mode)

    async def handle_dictation_command(self, parsed_dictation: DictationCommandParsedEvent) -> None:
        command = parsed_dictation.command
        if isinstance(command, DictationStartCommand):
            await self.start_session(DictationMode.HIDDEN)
        elif isinstance(command, DictationStopCommand):
            await self.stop_session(run_in_background=True)
        elif isinstance(command, DictationPauseToggleCommand):
            if not self.allow_pause_toggle():
                return
            with self.state_lock:
                current_state = self.current_state
            if current_state == DictationState.RECORDING:
                await self.pause_session()
            elif current_state == DictationState.PAUSED:
                await self.unpause_session()
        elif isinstance(command, DictationTypeCommand):
            await self.start_session(DictationMode.TYPE)
        elif isinstance(command, DictationSmartStartCommand):
            if self.llm_service is not None:
                await self.start_session(DictationMode.SMART)
        elif isinstance(command, DictationAmendStartCommand):
            if self.llm_service is not None:
                await self.start_amend_session()

    async def start_amend_session(self) -> None:
        captured = await self.input_service.run(self.text_service.capture_selection_via_copy)
        if not captured or not captured.strip():
            logger.warning("Amend mode: no text captured — keep focus on the app with the selection")
            return
        with self.state_lock:
            self.amend_clipboard_snapshot = captured.strip()
        await self.start_session(DictationMode.AMEND)

    async def finalize_recording_session(self, session: DictationSession) -> None:
        await self.event_bus.publish(DictationSessionEvent(mode=str(session.mode), state="transcribing"))
        spans = self.asr.drain_spans()
        predecoded = await self.asr.drain_predecoded()
        with self.state_lock:
            if self.current_state == DictationState.SHUTTING_DOWN:
                return
        try:
            if predecoded:
                tail_pairs = await self.asr.transcribe_span_pairs(spans)
                raw_final = " ".join(self.asr.render_span_pairs(predecoded + tail_pairs).split())
            else:
                raw_final = " ".join((await self.asr.transcribe_spans(spans)).split())
        except Exception:
            logger.exception("Parakeet batch transcription failed")
            raw_final = ""

        stripped = strip_control_words(
            raw_final,
            self.control_phrases,
            self.terminal_triggers,
            strip_trailing_fragments=True,
        )
        final_text = self.hotword_service.apply_corrections(stripped)

        with self.state_lock:
            if self.current_state == DictationState.SHUTTING_DOWN:
                return
            live = self.current_session
            if live and live.session_id == session.session_id:
                session = live.model_copy(update={"accumulated_text": final_text})
                self.current_session = session

        amend_clipboard_error = False
        hotwords_snapshot = tuple(self.hotword_service.get_hotwords())
        skills_snapshot = (
            self.skill_service.get_amend_skills()
            if session.mode == DictationMode.AMEND and self.config.llm.uses_local_endpoint()
            else ()
        )
        with self.state_lock:
            if self.current_state == DictationState.SHUTTING_DOWN:
                return
            if session.mode in LLM_MODES and final_text:
                if session.mode == DictationMode.AMEND and not self.amend_clipboard_snapshot:
                    logger.error("Amend mode: clipboard snapshot missing")
                    self.current_session = None
                    self.set_state(DictationState.IDLE)
                    amend_clipboard_error = True
                else:
                    self.set_state(DictationState.PROCESSING_LLM)
                    if session.mode == DictationMode.AMEND:
                        prompt_steps = []
                        agentic_prompt = ""
                    elif self.agentic_service is not None:
                        prompt_steps = self.agentic_service.get_prompt_steps_for_inference()
                        agentic_prompt = "\n\n".join(prompt_steps)
                    else:
                        default_prompt = "Fix grammar and improve clarity."
                        prompt_steps = [default_prompt]
                        agentic_prompt = default_prompt
                    llm_session_id = str(uuid.uuid4())
                    self.pending_llm_session = LLMSession(
                        session_id=llm_session_id,
                        raw_text=final_text,
                        agentic_prompt=agentic_prompt,
                        prompt_steps=prompt_steps,
                        clipboard_text=self.amend_clipboard_snapshot if session.mode == DictationMode.AMEND else None,
                        hotwords=hotwords_snapshot,
                        skills=skills_snapshot,
                    )
            else:
                self.current_session = None
                self.set_state(DictationState.IDLE)

        llm_started = session.mode in LLM_MODES and bool(final_text) and self.pending_llm_session is not None
        if amend_clipboard_error or llm_started:
            await self.publish_modifier_cleared()

        if llm_started and self.pending_llm_session is not None:
            dual = "amend" if session.mode == DictationMode.AMEND else "smart"
            await self.event_bus.publish(DictationSessionEvent(mode=dual, state="stopped", raw_text=final_text))
            await self.event_bus.publish(
                LLMProcessingStartedEvent(
                    raw_text=final_text,
                    agentic_prompt=self.pending_llm_session.agentic_prompt,
                    prompt_steps=list(self.pending_llm_session.prompt_steps),
                    session_id=self.pending_llm_session.session_id,
                )
            )
        elif session.mode in LLM_MODES:
            await self.exit_dictation_ui(reset_modifiers=False)
        elif session.mode in PASTE_ONCE_MODES:
            await self.paste_finished_transcript(session, final_text)

    async def paste_finished_transcript(self, session: DictationSession, final_text: str) -> None:
        if session.mode in (DictationMode.HIDDEN, DictationMode.TYPE):
            await self.event_bus.publish(
                DictationSessionEvent(mode=str(session.mode), state="stopped", accumulated_text=final_text)
            )
        if final_text:
            add_trailing_space = session.mode != DictationMode.TYPE
            await self.text_service.input_text(text=final_text, add_trailing_space=add_trailing_space)
            self.activity_tracker.log_dictation(
                text=final_text,
                mode=str(session.mode),
                session_id=session.session_id,
                llm_enhanced=False,
                active_modifiers=set(session.active_modifiers),
            )
        await self.exit_dictation_ui(reset_modifiers=True)

    async def monitor_type_silence(self) -> None:
        try:
            timeout = self.config.dictation.type_dictation_silence_timeout
            max_runtime = self.config.dictation.type_silence_monitor_max_seconds
            start_time = time.monotonic()

            while True:
                if time.monotonic() - start_time > max_runtime:
                    logger.warning("Type silence monitoring exceeded max runtime (%ss), auto-stopping", max_runtime)
                    break

                await asyncio.sleep(0.1)

                with self.state_lock:
                    session = self.current_session
                    state = self.current_state
                    if not session or session.mode != DictationMode.TYPE:
                        return
                    if state != DictationState.RECORDING:
                        continue

                idle = self.asr.trailing_silence_seconds()
                if idle is None or idle < timeout:
                    continue
                break

            await self.stop_session()

        except asyncio.CancelledError:
            return

    def cancel_type_silence_task(self) -> None:
        task = self.type_silence_task
        self.type_silence_task = None
        if task and not task.done():
            # Do not cancel the task if it is the caller (monitor auto-stopping itself).
            if task is not asyncio.current_task():
                task.cancel()

    async def start_session(self, mode: DictationMode) -> None:
        session_id = str(uuid.uuid4())

        with self.state_lock:
            if self.current_session is not None:
                logger.warning("Cannot start %s dictation - session %s already active", mode, self.current_session.mode)
                return

            if self.current_state != DictationState.IDLE:
                logger.warning("Cannot start session - coordinator not in IDLE state (current: %s)", self.current_state)
                return

            if mode != DictationMode.AMEND:
                self.amend_clipboard_snapshot = None

            self.text_service.reset_session()

            initial_modifiers: set[DictationModifierId] = {"strip", "diminish"} if mode == DictationMode.TYPE else set()

            self.current_session = DictationSession(
                session_id=session_id,
                mode=mode,
                start_time=time.time(),
                accumulated_text="",
                active_modifiers=initial_modifiers,
                explicit_modifiers=set(),
            )
            self.set_state(DictationState.RECORDING)

        await self.event_bus.publish(DictationModeDisableOthersEvent(dictation_mode_active=True, dictation_mode=str(mode)))

        if initial_modifiers:
            label = ", ".join(modifier_display_label(m) for m in initial_modifiers)
            await self.event_bus.publish(
                DictationModifierStateChangedEvent(active=True, active_modifiers=initial_modifiers, display_label=label)
            )

        if mode in DICTATION_MODES:
            self.asr.start_session(initial_modifiers)

        if mode == DictationMode.SMART:
            await self.event_bus.publish(DictationSessionEvent(mode="smart", state="started"))
        elif mode == DictationMode.AMEND:
            await self.event_bus.publish(DictationSessionEvent(mode="amend", state="started"))
        elif mode == DictationMode.HIDDEN:
            await self.event_bus.publish(DictationSessionEvent(mode="hidden", state="started"))
        elif mode == DictationMode.TYPE:
            await self.event_bus.publish(DictationSessionEvent(mode="type", state="started"))
            self.type_silence_task = self.lifecycle.spawn(self.monitor_type_silence(), name="type-silence-monitor")

        await self.publish_status(True, mode)

    async def stop_session(self, *, run_in_background: bool = False) -> None:
        session_to_transcribe: Optional[DictationSession] = None
        session_to_finalize: Optional[DictationSession] = None

        with self.state_lock:
            session = self.current_session
            if not session:
                return

            if self.current_state in (DictationState.TRANSCRIBING, DictationState.PROCESSING_LLM):
                logger.warning("Stop session called while %s — ignoring duplicate call", self.current_state)
                return

            if session.mode == DictationMode.TYPE:
                self.cancel_type_silence_task()

            if session.mode in DICTATION_MODES:
                self.set_state(DictationState.TRANSCRIBING)
                session_to_transcribe = session
            else:
                self.current_session = None
                self.set_state(DictationState.IDLE)
                session_to_finalize = session

        if session_to_transcribe is not None:
            if run_in_background:
                self.finalize_task = self.lifecycle.spawn(
                    self.finalize_recording_session(session_to_transcribe), name="dictation-finalize"
                )
            else:
                await self.finalize_recording_session(session_to_transcribe)
            return

        if session_to_finalize is not None:
            await self.exit_dictation_ui(reset_modifiers=True)

    async def exit_dictation_ui(self, reset_modifiers: bool) -> None:
        if reset_modifiers:
            await self.publish_modifier_cleared()
        await self.event_bus.publish(DictationModeDisableOthersEvent(dictation_mode_active=False, dictation_mode="inactive"))
        await self.publish_status(False, DictationMode.INACTIVE)

    async def publish_status(self, is_active: bool, mode: DictationMode) -> None:
        await self.event_bus.publish(
            DictationStatusChangedEvent(
                is_active=is_active,
                mode=str(mode),
                show_ui=is_active,
                stop_command=self.config.dictation.stop_trigger if is_active else None,
            )
        )

    async def shutdown(self) -> None:
        with self.state_lock:
            self.set_state(DictationState.SHUTTING_DOWN)
            has_active_session = self.current_session is not None

        self.cancel_type_silence_task()

        if self.finalize_task and not self.finalize_task.done():
            self.finalize_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.finalize_task), timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        if self.llm_processing_task and not self.llm_processing_task.done():
            self.llm_processing_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.llm_processing_task), timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        if has_active_session:
            self.asr.drain_spans()
            self.asr.discard_predecoded()

        # Stop background pre-decode worker before releasing ParakeetEngine.
        self.asr.shutdown()

        self.text_service.shutdown()
        if self.llm_service is not None:
            await self.llm_service.shutdown()
        if self.agentic_service is not None:
            await self.agentic_service.shutdown()
        await self.alias_service.shutdown()
        await self.hotword_service.shutdown()
        await self.skill_service.shutdown()

        if self.asr_engine is not None:
            await self.asr_engine.shutdown()
            self.asr_engine = None

        with self.state_lock:
            self.current_session = None
            self.pending_llm_session = None

        await super().shutdown()
