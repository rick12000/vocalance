import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Signal

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.event_bus import EventBus
from vocalance.app.events.core_events import SettingsChangedEvent
from vocalance.app.events.dictation_events import (
    DictationSkillListUpdatedEvent,
    DictationSkillSaveFailedEvent,
    DictationSkillUiOperationEvent,
)
from vocalance.app.services.dictation_flow.llm.amend_skills import SkillParseError, parse_skill_document
from vocalance.app.ui.controls.qt_base_controller import QtBaseController


class QtSkillController(QtBaseController):
    skills_loaded = Signal(list)
    local_endpoint_state_changed = Signal(bool)
    operation_error = Signal(str)

    def __init__(
        self,
        event_bus: EventBus,
        config: GlobalAppConfig,
        on_open_settings: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(event_bus=event_bus, logger=logging.getLogger("QtSkillController"))
        self.config = config
        self._on_open_settings = on_open_settings
        self.skills: List[Dict[str, Any]] = []
        self.subscribe(DictationSkillListUpdatedEvent, self.on_skills_updated)
        self.subscribe(DictationSkillSaveFailedEvent, self.on_save_failed)
        self.subscribe(SettingsChangedEvent, self.on_settings_changed)

    def skill_ui(self, op: str, skill_id: str = "", raw_text: str = "") -> None:
        asyncio.create_task(
            self.event_bus.publish(
                DictationSkillUiOperationEvent(
                    op=op,
                    skill_id=skill_id,
                    raw_text=raw_text,
                )
            )
        )

    def on_skills_updated(self, event: DictationSkillListUpdatedEvent) -> None:
        self.skills = list(event.skills)
        self.skills_loaded.emit(self.skills)

    def on_save_failed(self, event: DictationSkillSaveFailedEvent) -> None:
        self.emit_status(event.message, True)
        self.operation_error.emit(event.message)

    def on_settings_changed(self, event: SettingsChangedEvent) -> None:
        if "llm.provider" in event.updated_settings:
            provider = str(event.updated_settings["llm.provider"])
        else:
            provider = str(event.all_settings.get("llm", {}).get("provider", self.config.llm.provider))
        self.local_endpoint_state_changed.emit(provider == "local_endpoint")

    def is_local_endpoint_enabled(self) -> bool:
        return self.config.llm.provider == "local_endpoint"

    def open_settings(self) -> None:
        if self._on_open_settings is not None:
            self._on_open_settings()

    def refresh_skills(self) -> None:
        self.skill_ui("refresh_list")

    def _validate(self, raw_text: str) -> bool:
        try:
            parse_skill_document(raw_text)
        except SkillParseError as exc:
            msg = str(exc)
            self.emit_status(msg, True)
            self.operation_error.emit(msg)
            return False
        return True

    def add_skill(self, raw_text: str) -> bool:
        if not self._validate(raw_text):
            return False
        self.skill_ui("add", raw_text=raw_text.strip())
        return True

    def update_skill(self, skill_id: str, raw_text: str) -> bool:
        if not self._validate(raw_text):
            return False
        self.skill_ui("update", skill_id=skill_id, raw_text=raw_text.strip())
        return True

    def delete_skill(self, skill_id: str) -> None:
        self.skill_ui("delete", skill_id=skill_id)
