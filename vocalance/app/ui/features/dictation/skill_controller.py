import asyncio
import logging
from typing import Any, Callable, Dict, List, Optional

from PySide6.QtCore import Signal

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.event_bus import EventBus
from vocalance.app.events.core_events import SettingsChangedEvent
from vocalance.app.events.dictation_events import (
    DictationSkillListUpdatedEvent,
    DictationSkillUiOperationEvent,
)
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
        self.subscribe(SettingsChangedEvent, self.on_settings_changed)

    def skill_ui(self, op: str, skill_id: str = "", description: str = "", content: str = "") -> None:
        asyncio.create_task(
            self.event_bus.publish(
                DictationSkillUiOperationEvent(
                    op=op,
                    skill_id=skill_id,
                    description=description,
                    content=content,
                )
            )
        )

    def on_skills_updated(self, event: DictationSkillListUpdatedEvent) -> None:
        self.skills = list(event.skills)
        self.skills_loaded.emit(self.skills)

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

    def add_skill(self, description: str, content: str) -> bool:
        desc = description.strip()
        body = content.strip()
        if not desc:
            self.emit_status("Please enter a skill description.", True)
            self.operation_error.emit("Please enter a skill description.")
            return False
        if not body:
            self.emit_status("Please enter skill instructions.", True)
            self.operation_error.emit("Please enter skill instructions.")
            return False
        self.skill_ui("add", description=desc, content=body)
        return True

    def update_skill(self, skill_id: str, description: str, content: str) -> bool:
        desc = description.strip()
        body = content.strip()
        if not desc:
            self.emit_status("Please enter a skill description.", True)
            self.operation_error.emit("Please enter a skill description.")
            return False
        if not body:
            self.emit_status("Please enter skill instructions.", True)
            self.operation_error.emit("Please enter skill instructions.")
            return False
        self.skill_ui("update", skill_id=skill_id, description=desc, content=body)
        return True

    def delete_skill(self, skill_id: str) -> None:
        self.skill_ui("delete", skill_id=skill_id)
