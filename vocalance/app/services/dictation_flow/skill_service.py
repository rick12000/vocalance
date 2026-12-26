from __future__ import annotations

import asyncio
import logging
import threading
import uuid
from datetime import datetime
from typing import Any, Dict, List

from vocalance.app.event_bus import EventBus
from vocalance.app.events.dictation_events import (
    DictationSkillListUpdatedEvent,
    DictationSkillSaveFailedEvent,
    DictationSkillUiOperationEvent,
)
from vocalance.app.lifecycle.worker import schedule_on_loop
from vocalance.app.services.base_service import Service
from vocalance.app.services.dictation_flow.llm.amend_skills import (
    AmendSkill,
    SkillParseError,
    parse_skill_document,
)
from vocalance.app.services.storage.storage_models import DictationSkill, DictationSkillsData
from vocalance.app.services.storage.storage_service import StorageService

logger = logging.getLogger(__name__)


class DictationSkillService(Service):
    """Persists user-defined Amend skills (YAML frontmatter + markdown body); thread-safe."""

    def __init__(
        self,
        event_bus: EventBus,
        storage: StorageService,
        event_loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(event_bus)
        self.storage = storage
        self.event_loop = event_loop
        self.skill_lock = threading.RLock()
        self.skills: Dict[str, DictationSkill] = {}
        self.subscribe(DictationSkillUiOperationEvent, self.handle_skill_ui_operation)

    async def handle_skill_ui_operation(self, event: DictationSkillUiOperationEvent) -> None:
        op = event.op
        if op == "add":
            await self.add_skill(event.raw_text)
        elif op == "update":
            await self.update_skill(event.skill_id, event.raw_text)
        elif op == "delete":
            await self.delete_skill(event.skill_id)
        elif op == "refresh_list":
            await self.load_skills()
            self.publish_skills_updated()

    async def initialize(self) -> bool:
        await self.load_skills()
        return True

    async def load_skills(self) -> None:
        try:
            data = await self.storage.read(DictationSkillsData)
        except Exception:
            logger.exception("Error loading dictation skills from storage")
            return
        if not isinstance(data, DictationSkillsData):
            logger.warning("Skills storage read did not return skills data; list stays empty")
            return
        with self.skill_lock:
            self.skills = {skill.id: skill for skill in data.skills}

    async def save_skills(self) -> bool:
        try:
            with self.skill_lock:
                data = DictationSkillsData(skills=list(self.skills.values()))
            return await self.storage.write(data)
        except Exception:
            logger.exception("Error saving dictation skills")
            return False

    def get_skills(self) -> List[Dict[str, Any]]:
        with self.skill_lock:
            return [skill.model_dump() for skill in self.skills.values()]

    def get_amend_skills(self) -> tuple[AmendSkill, ...]:
        """Return an immutable snapshot of saved skills for an Amend request."""
        with self.skill_lock:
            return tuple(
                AmendSkill(id=skill.id, name=skill.name, description=skill.description, content=skill.content)
                for skill in self.skills.values()
            )

    def publish_skills_updated(self) -> None:
        skills_copy = self.get_skills()
        if self.event_loop.is_closed():
            return
        schedule_on_loop(self.event_loop, self.event_bus.publish(DictationSkillListUpdatedEvent(skills=skills_copy)))

    def publish_save_failed(self, message: str) -> None:
        if self.event_loop.is_closed():
            return
        schedule_on_loop(self.event_loop, self.event_bus.publish(DictationSkillSaveFailedEvent(message=message)))

    async def add_skill(self, raw_text: str) -> bool:
        try:
            parsed = parse_skill_document(raw_text)
        except SkillParseError as exc:
            self.publish_save_failed(str(exc))
            return False
        skill = DictationSkill(
            id=str(uuid.uuid4()),
            name=parsed.name,
            description=parsed.description,
            content=parsed.content,
            created_at=datetime.now().isoformat(),
        )
        with self.skill_lock:
            self.skills[skill.id] = skill
        success = await self.save_skills()
        if success:
            self.publish_skills_updated()
        else:
            with self.skill_lock:
                self.skills.pop(skill.id, None)
            self.publish_save_failed("Could not save skill.")
        return success

    async def update_skill(self, skill_id: str, raw_text: str) -> bool:
        try:
            parsed = parse_skill_document(raw_text)
        except SkillParseError as exc:
            self.publish_save_failed(str(exc))
            return False
        with self.skill_lock:
            existing = self.skills.get(skill_id)
            if existing is None:
                logger.warning("Cannot update unknown skill '%s'", skill_id)
                self.publish_save_failed("Skill not found.")
                return False
            self.skills[skill_id] = existing.model_copy(
                update={
                    "name": parsed.name,
                    "description": parsed.description,
                    "content": parsed.content,
                }
            )
        success = await self.save_skills()
        if success:
            self.publish_skills_updated()
        else:
            with self.skill_lock:
                self.skills[skill_id] = existing
            self.publish_save_failed("Could not save skill.")
        return success

    async def delete_skill(self, skill_id: str) -> bool:
        with self.skill_lock:
            existing = self.skills.pop(skill_id, None)
        if existing is None:
            return False
        success = await self.save_skills()
        if success:
            self.publish_skills_updated()
        else:
            with self.skill_lock:
                self.skills[skill_id] = existing
        return success

    async def shutdown(self) -> None:
        await self.save_skills()
        await super().shutdown()
