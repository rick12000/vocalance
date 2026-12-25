from __future__ import annotations

import gc
import logging
import time
from typing import Optional

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.event_bus import EventBus
from vocalance.app.events.core_events import (
    CommandAudioSegmentReadyEvent,
    CommandTextRecognizedEvent,
    RecognizedWord,
    UtteranceRecognizedEvent,
)
from vocalance.app.events.dictation_events import DictationModeDisableOthersEvent
from vocalance.app.lifecycle.worker import run_blocking
from vocalance.app.services.base_service import Service
from vocalance.app.services.command_flow.speech_recognition.vosk_engine import VoskEngine

logger = logging.getLogger(__name__)


class CommandSpeechService(Service):
    """Owns the Vosk engine; command mode publishes text, dictation publishes word timings."""

    def __init__(self, event_bus: EventBus, config: GlobalAppConfig) -> None:
        super().__init__(event_bus)
        self._config = config
        self._dictation_active: bool = False
        self.vosk_engine: Optional[VoskEngine] = None

        self.subscribe(CommandAudioSegmentReadyEvent, self._handle_command_audio_segment)
        self.subscribe(DictationModeDisableOthersEvent, self._handle_dictation_mode_change)

    async def initialize(self) -> bool:
        """Load Vosk on a daemon worker thread."""
        cfg = self._config

        def _load_vosk() -> VoskEngine:
            return VoskEngine(
                model_path=cfg.asset_paths.get_vosk_model_path(),
                sample_rate=cfg.stt.sample_rate,
                config=cfg,
            )

        self.vosk_engine = await run_blocking(_load_vosk, name="vosk-load")
        logger.info("Vosk engine initialized")
        return True

    async def _handle_command_audio_segment(self, event: CommandAudioSegmentReadyEvent) -> None:
        words: list[RecognizedWord] = []
        try:
            if self._dictation_active:
                words = await self.vosk_engine.recognize_words(event.audio_bytes)
            else:
                start = time.time()
                recognized_text = await self.vosk_engine.recognize(event.audio_bytes, event.sample_rate)
                processing_time = (time.time() - start) * 1000
                if recognized_text and recognized_text.strip():
                    await self.event_bus.publish(
                        CommandTextRecognizedEvent(
                            text=recognized_text, processing_time_ms=processing_time, engine="vosk", mode="command"
                        )
                    )
        finally:
            await self.event_bus.publish(UtteranceRecognizedEvent(utterance_id=event.utterance_id, words=words))

    async def _handle_dictation_mode_change(self, event: DictationModeDisableOthersEvent) -> None:
        self._dictation_active = event.dictation_mode_active

    async def shutdown(self) -> None:
        if self.vosk_engine is not None:
            await self.vosk_engine.shutdown()
            self.vosk_engine = None
        gc.collect()
        await super().shutdown()
