from __future__ import annotations

import asyncio
import logging
import time
from typing import Dict, Optional, Type

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.config.command_types import (
    BaseCommand,
    DictationAmendStartCommand,
    DictationPauseToggleCommand,
    DictationSmartStartCommand,
    DictationStartCommand,
    DictationStopCommand,
    DictationTypeCommand,
    DictationVisualStartCommand,
    ExactMatchCommand,
    GridSelectCommand,
    GridShowCommand,
    MarkCreateCommand,
    MarkDeleteCommand,
    MarkExecuteCommand,
    MarkResetCommand,
    MarkVisualizeCancelCommand,
    MarkVisualizeCommand,
    ParameterizedCommand,
    PauseCommand,
    RepeatCommand,
    ResumeCommand,
)
from vocalance.app.event_bus import EventBus
from vocalance.app.events.base_event import BaseEvent
from vocalance.app.events.command_events import (
    AutomationCommandParsedEvent,
    DictationCommandParsedEvent,
    GridCommandParsedEvent,
    MarkCommandParsedEvent,
    SystemControlCommandParsedEvent,
)
from vocalance.app.events.core_events import CommandTextRecognizedEvent, CustomSoundRecognizedEvent
from vocalance.app.events.sound_events import SoundMappingsResponseEvent, SoundToCommandMappingUpdatedEvent
from vocalance.app.services.base_service import Service
from vocalance.app.services.command_flow.parsing.command_projection import load_action_map
from vocalance.app.services.command_flow.parsing.text_command_parse import (
    CommandParserTriggers,
    build_triggers_from_config,
    parse_full_command_text,
)
from vocalance.app.services.command_flow.pause_state_manager import PauseStateManager
from vocalance.app.services.storage.storage_service import StorageService

logger = logging.getLogger(__name__)

PARSED_EVENT_BY_COMMAND: Dict[Type[BaseCommand], Type[BaseEvent]] = {
    DictationStartCommand: DictationCommandParsedEvent,
    DictationStopCommand: DictationCommandParsedEvent,
    DictationPauseToggleCommand: DictationCommandParsedEvent,
    DictationTypeCommand: DictationCommandParsedEvent,
    DictationSmartStartCommand: DictationCommandParsedEvent,
    DictationVisualStartCommand: DictationCommandParsedEvent,
    DictationAmendStartCommand: DictationCommandParsedEvent,
    ExactMatchCommand: AutomationCommandParsedEvent,
    ParameterizedCommand: AutomationCommandParsedEvent,
    MarkCreateCommand: MarkCommandParsedEvent,
    MarkExecuteCommand: MarkCommandParsedEvent,
    MarkDeleteCommand: MarkCommandParsedEvent,
    MarkVisualizeCommand: MarkCommandParsedEvent,
    MarkResetCommand: MarkCommandParsedEvent,
    MarkVisualizeCancelCommand: MarkCommandParsedEvent,
    GridShowCommand: GridCommandParsedEvent,
    GridSelectCommand: GridCommandParsedEvent,
    PauseCommand: SystemControlCommandParsedEvent,
    ResumeCommand: SystemControlCommandParsedEvent,
}


def is_repeatable_command(command: BaseCommand) -> bool:
    """Return whether ``repeat`` should replay ``command``.

    Automation commands are repeatable. So is the go command, which is a grid
    show in click mode, including ``go`` with a cell count. Hover, drag, cell
    selection, marks, and dictation are not.
    """
    if isinstance(command, (ExactMatchCommand, ParameterizedCommand)):
        return True
    return isinstance(command, GridShowCommand) and command.click_mode == "click"


def recover_trailing_command(
    normalized: str,
    triggers: CommandParserTriggers,
    action_map: Dict[str, object],
) -> Optional[tuple[str, BaseCommand]]:
    """Recover an exact command suffix when a stray leading word caused no-match."""
    words = normalized.split()
    for split_idx in range(1, len(words)):
        suffix = " ".join(words[split_idx:])
        if suffix not in action_map:
            continue
        recovered = parse_full_command_text(suffix, triggers, action_map)
        if isinstance(recovered, BaseCommand):
            return suffix, recovered
    return None


class CentralizedCommandParser(Service):
    """Orchestrates text → command: min interval gate, pause gate, one action-map load, parse pipeline, publish."""

    def __init__(
        self,
        event_bus: EventBus,
        app_config: GlobalAppConfig,
        storage: StorageService,
        pause_state_manager: Optional[PauseStateManager] = None,
    ) -> None:
        super().__init__(event_bus)
        self.app_config = app_config
        self.storage = storage
        self.sound_to_command_mapping: Dict[str, str] = {}
        self.pause_state_manager = pause_state_manager
        self.triggers: CommandParserTriggers = build_triggers_from_config(app_config)
        self._command_interval_lock = asyncio.Lock()
        self._last_command_executed_mono: Optional[float] = None
        self._last_repeatable_command: Optional[BaseCommand] = None

        self.subscribe(CommandTextRecognizedEvent, self.handle_command_text_recognized)
        self.subscribe(CustomSoundRecognizedEvent, self.handle_custom_sound_recognized)
        self.subscribe(SoundToCommandMappingUpdatedEvent, self.handle_sound_mapping_updated)
        self.subscribe(SoundMappingsResponseEvent, self.handle_sound_mappings_response)

    async def process_text_input(self, text: str, source: Optional[str] = None) -> None:
        """Normalize text, apply rate limiting and pause rules, parse, and publish when matched."""
        if not text or not text.strip():
            return
        src = source or "unknown"
        async with self._command_interval_lock:
            now = time.monotonic()
            min_interval_s = self.app_config.command_parser.min_command_interval_ms / 1000.0
            if self._last_command_executed_mono is not None and (now - self._last_command_executed_mono) < min_interval_s:
                logger.info(
                    "[PARSER] throttled %r (dt=%.0f ms < %.0f ms)",
                    text,
                    (now - self._last_command_executed_mono) * 1000.0,
                    min_interval_s * 1000.0,
                )
                return

            normalized = text.lower().strip()
            action_map = await load_action_map(self.storage)
            parsed = parse_full_command_text(normalized, self.triggers, action_map)

            if not isinstance(parsed, BaseCommand):
                recovered_match = recover_trailing_command(
                    normalized=normalized,
                    triggers=self.triggers,
                    action_map=action_map,
                )
                if recovered_match is not None:
                    suffix, recovered_command = recovered_match
                    logger.info("[PARSER] recovered trailing command %r -> %r", normalized, suffix)
                    normalized = suffix
                    parsed = recovered_command

            if isinstance(parsed, BaseCommand):
                if self.pause_state_manager and not isinstance(parsed, ResumeCommand):
                    if self.pause_state_manager.is_paused():
                        logger.info("[PARSER] ignored %r while paused", normalized)
                        return

                if isinstance(parsed, RepeatCommand):
                    if self._last_repeatable_command is not None:
                        await self.publish_command_event(self._last_repeatable_command, src)
                        self._last_command_executed_mono = time.monotonic()
                    return

                logger.info("[PARSER] %r -> %s", normalized, type(parsed).__name__)
                await self.publish_command_event(parsed, src)
                self._last_command_executed_mono = time.monotonic()
                if is_repeatable_command(parsed):
                    self._last_repeatable_command = parsed
            else:
                logger.info("[PARSER] no-match %r -> %s", normalized, type(parsed).__name__)

    async def publish_command_event(self, command: BaseCommand, source: Optional[str]) -> None:
        """Instantiate the parsed-event type for ``command`` and publish it on the bus."""
        event_cls = PARSED_EVENT_BY_COMMAND.get(type(command))
        if event_cls is None:
            raise ValueError(f"No parsed event registered for command type {type(command).__name__}")
        await self.event_bus.publish(event_cls(source=source, command=command))

    async def handle_command_text_recognized(self, text_recognized: CommandTextRecognizedEvent) -> None:
        await self.process_text_input(text=text_recognized.text, source="stt")

    async def handle_custom_sound_recognized(self, sound_recognized: CustomSoundRecognizedEvent) -> None:
        phrase = sound_recognized.mapped_command or self.sound_to_command_mapping.get(sound_recognized.label)
        if not phrase:
            return
        await self.process_text_input(text=phrase, source="sound")

    async def handle_sound_mapping_updated(self, mapping_update: SoundToCommandMappingUpdatedEvent) -> None:
        self.sound_to_command_mapping[mapping_update.sound_label] = mapping_update.command_phrase

    async def handle_sound_mappings_response(self, mappings_snapshot: SoundMappingsResponseEvent) -> None:
        self.sound_to_command_mapping = mappings_snapshot.mappings
