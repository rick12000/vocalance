from __future__ import annotations

import asyncio
import logging
import re
import threading
import time
import uuid
from typing import Optional

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.config.command_types import (
    DictationAmendStartCommand,
    DictationPauseToggleCommand,
    DictationSmartStartCommand,
    DictationStartCommand,
    DictationStopCommand,
    DictationTypeCommand,
    DictationVisualStartCommand,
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
    FinalDictationTextEvent,
    LLMProcessingCompletedEvent,
    LLMProcessingFailedEvent,
    LLMProcessingReadyEvent,
    LLMProcessingStartedEvent,
    PartialDictationTextEvent,
)
from vocalance.app.lifecycle.cancellation import CancellationToken
from vocalance.app.lifecycle.lifecycle import AppLifecycle
from vocalance.app.lifecycle.worker import run_blocking
from vocalance.app.services.activity_tracker import ActivityTracker
from vocalance.app.services.base_service import Service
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
from vocalance.app.services.dictation_flow.span_transcript import Span, SpanTranscript
from vocalance.app.services.dictation_flow.speech_recognition.xasr_engine import SPAN_GAP_SEC, SpanText, XASREngine
from vocalance.app.services.dictation_flow.text_input_service import DictationTextInput
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState, LLMSession
from vocalance.app.services.keyboard_input_service import KeyboardInputService
from vocalance.app.services.storage.storage_service import StorageService
from vocalance.app.utils.llm_dep_check import llm_deps_available

ASR_CHUNK_DICTATION_MODES: tuple[DictationMode, ...] = (
    DictationMode.TYPE,
    DictationMode.SMART,
    DictationMode.VISUAL,
    DictationMode.HIDDEN,
    DictationMode.AMEND,
)

TRANSCRIPT_UI_MODES: tuple[DictationMode, ...] = (
    DictationMode.SMART,
    DictationMode.VISUAL,
    DictationMode.AMEND,
)

PASTE_ONCE_MODES: tuple[DictationMode, ...] = (
    DictationMode.VISUAL,
    DictationMode.HIDDEN,
    DictationMode.TYPE,
)

STREAMING_LLM_MODES: tuple[DictationMode, ...] = (DictationMode.SMART, DictationMode.AMEND)

VALID_DICTATION_STATE_TRANSITIONS: dict[DictationState, frozenset[DictationState]] = {
    DictationState.IDLE: frozenset({DictationState.RECORDING, DictationState.SHUTTING_DOWN}),
    DictationState.RECORDING: frozenset(
        {DictationState.PAUSED, DictationState.PROCESSING_LLM, DictationState.IDLE, DictationState.SHUTTING_DOWN}
    ),
    DictationState.PAUSED: frozenset({DictationState.RECORDING, DictationState.IDLE, DictationState.SHUTTING_DOWN}),
    DictationState.PROCESSING_LLM: frozenset({DictationState.IDLE, DictationState.SHUTTING_DOWN}),
    DictationState.SHUTTING_DOWN: frozenset(),
}

logger = logging.getLogger(__name__)
PAUSE_TOGGLE_COOLDOWN_SEC = 0.6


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


class DictationASRController:
    def __init__(self, coordinator: DictationCoordinator) -> None:
        self.coordinator = coordinator
        self.asr_session = None
        self.transcript = SpanTranscript(format_span=coordinator.segment_pipeline.prepare)

    def halt_streaming_capturer(self) -> SpanText:
        if self.asr_session is None:
            return []
        tail = self.asr_session.stop()
        self.asr_session = None
        return tail

    def utterance_idle_seconds(self) -> Optional[float]:
        if self.asr_session is None:
            return None
        return self.asr_session.utterance_idle_seconds()

    def mark_transcript_active(self) -> None:
        if self.asr_session is not None:
            self.asr_session.mark_transcript_active()

    def try_open_dictation_stream(self) -> None:
        engine = self.coordinator.asr_engine
        if not engine:
            logger.error("XASREngine unavailable — cannot start dictation stream")
            return
        self.asr_session = engine.create_session(
            self.coordinator.gui_event_loop,
            self.on_transcript,
            hotwords=self.coordinator.hotword_service.stream_hotwords(),
        )

    def feed_audio(self, audio_bytes: bytes, sample_rate: int) -> None:
        if self.asr_session is not None:
            self.asr_session.add_audio_pcm16(audio_bytes, sample_rate)

    def pause_stream(self) -> None:
        if self.asr_session is not None:
            self.asr_session.add_silence(SPAN_GAP_SEC)

    def start_span(self, modifiers: set[DictationModifierId], explicit_modifiers: set[DictationModifierId]) -> None:
        self.transcript.start_span(modifiers, explicit_modifiers)
        if self.asr_session is not None:
            self.asr_session.start_new_span()

    async def on_transcript(self, committed: SpanText, provisional: SpanText) -> None:
        with self.coordinator.state_lock:
            session = self.coordinator.current_session
        if not session or session.mode not in ASR_CHUNK_DICTATION_MODES:
            return

        await self.commit(committed, session)

        if session.mode in TRANSCRIPT_UI_MODES:
            partial_text = self.transcript.preview(provisional)
            if partial_text:
                await self.coordinator.event_bus.publish(PartialDictationTextEvent(text=partial_text, segment_id=""))

    async def commit(self, committed: SpanText, session: DictationSession) -> None:
        finished = self.transcript.commit(committed)
        with self.coordinator.state_lock:
            live = self.coordinator.current_session
            if live and live.session_id == session.session_id:
                self.coordinator.current_session = live.model_copy(update={"accumulated_text": self.transcript.render(end=None)})
        await self.publish_final(finished, session)

    async def publish_final(self, texts: list[str], session: DictationSession) -> None:
        if session.mode not in TRANSCRIPT_UI_MODES:
            return
        for text in texts:
            await self.coordinator.event_bus.publish(FinalDictationTextEvent(text=text, segment_id=str(uuid.uuid4())))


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
        logger.warning(f"LLM processing failed: {llm_failure.error_message}")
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
        if llm_session.clipboard_text is not None:
            await self.coordinator.llm_service.process_amend_streaming(
                llm_session.clipboard_text,
                llm_session.raw_text,
                llm_session.agentic_prompt,
                stream_session_id=sid,
                prompt_steps=prompt_steps,
            )
        else:
            await self.coordinator.llm_service.process_dictation_streaming(
                llm_session.raw_text,
                llm_session.agentic_prompt,
                stream_session_id=sid,
                prompt_steps=prompt_steps,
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
        self.llm_processing_task: Optional[asyncio.Task] = None

        self.asr_engine: Optional[XASREngine] = None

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

        self.segment_pipeline = DictationSegmentPipeline(self.alias_service)
        self._control_phrases = active_dictation_control_phrases(config.dictation)
        self._terminal_triggers = (config.dictation.stop_trigger, config.dictation.pause_trigger)
        self.asr = DictationASRController(self)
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
        if self.current_state == DictationState.RECORDING:
            self.asr.feed_audio(event.pcm_bytes, event.sample_rate)

    def allow_pause_toggle(self) -> bool:
        now = time.monotonic()
        if now - self.last_pause_toggle_mono < PAUSE_TOGGLE_COOLDOWN_SEC:
            return False
        self.last_pause_toggle_mono = now
        return True

    async def handle_dictation_control(self, event: DictationControlEvent) -> None:
        if self.current_state != DictationState.RECORDING:
            return
        if event.action == "stop":
            await self.event_bus.publish(DictationStopWordDetectedEvent(mode=str(self.active_mode)))
            await self.stop_session()
            return
        if event.action == "pause":
            if not self.allow_pause_toggle():
                return
            self.asr.pause_stream()
            await self.pause_session()
            return
        await self.toggle_modifier(event.action)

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
        cfg = self.config

        def load_xasr() -> XASREngine:
            return XASREngine(config=cfg)

        try:
            self.asr_engine = await run_blocking(load_xasr, name="xasr-load")
        except Exception:
            logger.exception("Failed to load XASREngine")
            return False

        text_init_result = self.text_service.initialize()

        if self.llm_service is not None and self.agentic_service is not None:
            llm_init_result = self.llm_service.initialize()
            results = await asyncio.gather(
                self.agentic_service.initialize(),
                self.alias_service.initialize(),
                self.hotword_service.initialize(),
                return_exceptions=True,
            )
            results.append(text_init_result)
            results.append(llm_init_result)
        else:
            results = await asyncio.gather(
                self.alias_service.initialize(),
                self.hotword_service.initialize(),
                return_exceptions=True,
            )
            results.append(text_init_result)

        if any(isinstance(r, Exception) or not r for r in results):
            logger.error("Service initialization failed")
            return False

        return True

    @property
    def prompts(self):
        return self.agentic_service

    @property
    def aliases(self) -> DictationAliasService:
        return self.alias_service

    @property
    def hotwords(self) -> DictationHotwordService:
        return self.hotword_service

    async def toggle_modifier(self, mid: DictationModifierId) -> None:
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
        self.asr.start_span(current_mods, explicit_mods)
        await self.event_bus.publish(
            DictationModifierStateChangedEvent(active=active, active_modifiers=current_mods, display_label=label)
        )

    async def publish_modifier_cleared(self) -> None:
        await self.event_bus.publish(DictationModifierStateChangedEvent(active=False, active_modifiers=set(), display_label=""))

    async def pause_session(self) -> None:
        """Freeze audio ingestion and re-enable command flow, preserving all session state."""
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
        """Resume audio ingestion and re-suppress command flow, restoring the active session."""
        session: Optional[DictationSession] = None
        with self.state_lock:
            if self.current_state != DictationState.PAUSED:
                logger.warning("Cannot unpause — not in PAUSED state (current: %s)", self.current_state)
                return
            session = self.current_session
            if session is None:
                return
            self.set_state(DictationState.RECORDING)

        self.asr.mark_transcript_active()
        await self.event_bus.publish(DictationModeDisableOthersEvent(dictation_mode_active=True, dictation_mode=str(session.mode)))
        await self.event_bus.publish(DictationPausedStateEvent(is_paused=False, mode=str(session.mode)))
        logger.info("Dictation session unpaused (mode=%s)", session.mode)

    async def handle_dictation_command(self, parsed_dictation: DictationCommandParsedEvent) -> None:
        command = parsed_dictation.command
        if isinstance(command, DictationStartCommand):
            await self.start_session(DictationMode.HIDDEN)
        elif isinstance(command, DictationStopCommand):
            await self.stop_session()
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
        elif isinstance(command, DictationVisualStartCommand):
            await self.start_session(DictationMode.VISUAL)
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

    async def stop_streaming_mode(self, session: DictationSession) -> None:
        tail = self.asr.halt_streaming_capturer()

        with self.state_lock:
            live = self.current_session
        if live and live.session_id == session.session_id:
            session = live

        await self.asr.commit(tail, session)
        await self.asr.publish_final(self.asr.transcript.close_spans(end=len(self.asr.transcript.spans)), session)
        raw_final = " ".join(self.asr.transcript.render(end=None).split())
        final_text = strip_control_words(
            raw_final,
            self._control_phrases,
            self._terminal_triggers,
            strip_trailing_fragments=True,
        )
        session = session.model_copy(update={"accumulated_text": final_text})

        amend_clipboard_error = False
        with self.state_lock:
            if session.mode in STREAMING_LLM_MODES and final_text:
                if session.mode == DictationMode.AMEND and not self.amend_clipboard_snapshot:
                    logger.error("Amend mode: clipboard snapshot missing")
                    self.current_session = None
                    self.set_state(DictationState.IDLE)
                    amend_clipboard_error = True
                else:
                    self.set_state(DictationState.PROCESSING_LLM)
                    default_prompt = (
                        "Fix grammar and improve clarity."
                        if session.mode == DictationMode.SMART
                        else "Follow the spoken instructions when transforming the text."
                    )
                    if self.agentic_service is not None:
                        prompt_steps = self.agentic_service.get_prompt_steps_for_inference()
                        agentic_prompt = "\n\n".join(prompt_steps)
                    else:
                        prompt_steps = [default_prompt]
                        agentic_prompt = default_prompt
                    llm_session_id = str(uuid.uuid4())
                    self.pending_llm_session = LLMSession(
                        session_id=llm_session_id,
                        raw_text=final_text,
                        agentic_prompt=agentic_prompt,
                        prompt_steps=prompt_steps,
                        clipboard_text=self.amend_clipboard_snapshot if session.mode == DictationMode.AMEND else None,
                    )
            else:
                self.current_session = None
                self.set_state(DictationState.IDLE)

        llm_started = session.mode in STREAMING_LLM_MODES and final_text and self.pending_llm_session
        if amend_clipboard_error or llm_started:
            await self.publish_modifier_cleared()

        if llm_started:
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
        elif session.mode in STREAMING_LLM_MODES:
            await self.exit_dictation_ui(reset_modifiers=False)
        elif session.mode in PASTE_ONCE_MODES:
            await self.paste_finished_transcript(session, final_text)

    async def paste_finished_transcript(self, session: DictationSession, final_text: str) -> None:
        if session.mode in (DictationMode.VISUAL, DictationMode.HIDDEN):
            await self.event_bus.publish(DictationSessionEvent(mode=session.mode, state="stopped", accumulated_text=final_text))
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

                idle = self.asr.utterance_idle_seconds()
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
            # Do not cancel the task if it is the caller — this happens when the
            # monitor fires stop_session itself.  Cancelling our own task would
            # inject CancelledError into stop_streaming_mode and prevent the UI
            # teardown from completing.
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

            initial_modifiers = {"strip", "diminish"} if mode == DictationMode.TYPE else set()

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

        if mode in ASR_CHUNK_DICTATION_MODES:
            self.asr.transcript.reset(initial_modifiers)
            self.asr.try_open_dictation_stream()

        if mode == DictationMode.SMART:
            await self.event_bus.publish(DictationSessionEvent(mode="smart", state="started"))
        elif mode == DictationMode.AMEND:
            await self.event_bus.publish(DictationSessionEvent(mode="amend", state="started"))
        elif mode == DictationMode.VISUAL:
            await self.event_bus.publish(DictationSessionEvent(mode="visual", state="started"))
        elif mode == DictationMode.HIDDEN:
            await self.event_bus.publish(DictationSessionEvent(mode="hidden", state="started"))

        if mode == DictationMode.TYPE:
            self.type_silence_task = self.lifecycle.spawn(self.monitor_type_silence(), name="type-silence-monitor")

        await self.publish_status(True, mode)

    async def stop_session(self) -> None:
        streaming_session: Optional[DictationSession] = None
        session_to_finalize: Optional[DictationSession] = None

        with self.state_lock:
            session = self.current_session
            if not session:
                return

            if self.current_state == DictationState.PROCESSING_LLM:
                logger.warning("Stop session called while already processing LLM - ignoring duplicate call")
                return

            if session.mode == DictationMode.TYPE:
                self.cancel_type_silence_task()

            if session.mode in ASR_CHUNK_DICTATION_MODES:
                streaming_session = session
            else:
                self.current_session = None
                self.set_state(DictationState.IDLE)
                session_to_finalize = session

        if streaming_session is not None:
            await self.stop_streaming_mode(streaming_session)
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

        self.asr.halt_streaming_capturer()

        if self.llm_processing_task and not self.llm_processing_task.done():
            self.llm_processing_task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(self.llm_processing_task), timeout=2.0)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass

        if has_active_session:
            await self.stop_session()

        self.text_service.shutdown()
        if self.llm_service is not None:
            await self.llm_service.shutdown()
        if self.agentic_service is not None:
            await self.agentic_service.shutdown()
        await self.alias_service.shutdown()
        await self.hotword_service.shutdown()

        if self.asr_engine is not None:
            await self.asr_engine.shutdown()
            self.asr_engine = None

        with self.state_lock:
            self.current_session = None
            self.pending_llm_session = None

        await super().shutdown()
