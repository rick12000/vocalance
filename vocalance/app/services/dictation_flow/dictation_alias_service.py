import asyncio
import logging
import re
import threading
from typing import Dict

from vocalance.app.event_bus import EventBus
from vocalance.app.events.dictation_events import DictationAliasListUpdatedEvent, DictationAliasUiOperationEvent
from vocalance.app.lifecycle.worker import schedule_on_loop
from vocalance.app.services.base_service import Service
from vocalance.app.services.storage.storage_models import DictationAliasData
from vocalance.app.services.storage.storage_service import StorageService

logger = logging.getLogger(__name__)

ALIAS_FLAG_WORD = "insert"


class DictationAliasService(Service):
    """Persists dictation aliases and applies phrase substitution; thread-safe."""

    def __init__(
        self,
        event_bus: EventBus,
        storage: StorageService,
        event_loop: asyncio.AbstractEventLoop,
    ) -> None:
        super().__init__(event_bus)
        self.storage = storage
        self.event_loop = event_loop
        self.alias_lock = threading.RLock()
        self.aliases: Dict[str, str] = {}
        self.subscribe(DictationAliasUiOperationEvent, self.handle_alias_ui_operation)

    async def handle_alias_ui_operation(self, event: DictationAliasUiOperationEvent) -> None:
        op = event.op
        if op == "add":
            await self.add_alias(event.key, event.value)
        elif op == "update":
            await self.update_alias(event.key, event.value)
        elif op == "delete":
            await self.delete_alias(event.key)
        elif op == "refresh_list":
            await self.load_aliases()
            self.publish_alias_list_updated()

    async def initialize(self) -> bool:
        await self.load_aliases()
        return True

    async def load_aliases(self) -> None:
        try:
            data = await self.storage.read(DictationAliasData)
        except Exception:
            logger.exception("Error loading dictation aliases from storage")
            return
        with self.alias_lock:
            self.aliases = dict(data.aliases)

    async def save_aliases(self) -> bool:
        try:
            with self.alias_lock:
                data = DictationAliasData(aliases=dict(self.aliases))
            return await self.storage.write(data)
        except Exception:
            logger.exception("Error saving dictation aliases")
            return False

    def publish_alias_list_updated(self) -> None:
        with self.alias_lock:
            aliases_copy = dict(self.aliases)
        if self.event_loop.is_closed():
            return
        schedule_on_loop(self.event_loop, self.event_bus.publish(DictationAliasListUpdatedEvent(aliases=aliases_copy)))

    def get_aliases(self) -> Dict[str, str]:
        with self.alias_lock:
            return dict(self.aliases)

    async def add_alias(self, key: str, value: str) -> bool:
        key = key.strip().lower()
        value = value.strip()
        if not key or not value:
            logger.warning("Cannot add alias with empty key or value")
            return False
        with self.alias_lock:
            if key in self.aliases:
                logger.warning("Alias '%s' already exists, use update instead", key)
                return False
            self.aliases[key] = value
        success = await self.save_aliases()
        if success:
            self.publish_alias_list_updated()
        else:
            with self.alias_lock:
                del self.aliases[key]
        return success

    async def update_alias(self, key: str, value: str) -> bool:
        key = key.strip().lower()
        value = value.strip()
        if not key or not value:
            logger.warning("Cannot update alias with empty key or value")
            return False
        with self.alias_lock:
            if key not in self.aliases:
                logger.warning("Alias '%s' does not exist, use add instead", key)
                return False
            old_value = self.aliases[key]
            self.aliases[key] = value
        success = await self.save_aliases()
        if success:
            self.publish_alias_list_updated()
        else:
            with self.alias_lock:
                self.aliases[key] = old_value
        return success

    async def delete_alias(self, key: str) -> bool:
        key = key.strip().lower()
        with self.alias_lock:
            if key not in self.aliases:
                logger.warning("Alias '%s' does not exist", key)
                return False
            old_value = self.aliases.pop(key)
        success = await self.save_aliases()
        if success:
            self.publish_alias_list_updated()
        else:
            with self.alias_lock:
                self.aliases[key] = old_value
        return success

    def _snapshot_aliases_and_pattern(self) -> tuple[dict[str, str], re.Pattern[str]] | None:
        with self.alias_lock:
            if not self.aliases:
                return None
            aliases_copy = dict(self.aliases)
        escaped_keys = [re.escape(k) for k in sorted(aliases_copy.keys(), key=len, reverse=True)]
        if not escaped_keys:
            return None
        pattern = re.compile(rf"\b{ALIAS_FLAG_WORD}\s+({'|'.join(escaped_keys)})\b", flags=re.IGNORECASE)
        return aliases_copy, pattern

    def extract_aliases(self, text: str) -> tuple[str, dict[str, str]]:
        if not text:
            return text, {}
        snapshot = self._snapshot_aliases_and_pattern()
        if snapshot is None:
            return text, {}
        aliases_copy, pattern = snapshot
        alias_map: dict[str, str] = {}
        rebuilt_parts: list[str] = []
        cursor = 0
        for index, match in enumerate(pattern.finditer(text)):
            matched_key = match.group(1).lower()
            placeholder = f"vocalancealias{index}"
            alias_map[placeholder] = aliases_copy.get(matched_key, match.group(0))
            rebuilt_parts.append(text[cursor : match.start()])
            rebuilt_parts.append(placeholder)
            cursor = match.end()
        rebuilt_parts.append(text[cursor:])
        return "".join(rebuilt_parts), alias_map

    def apply_substitutions(self, text: str) -> str:
        if not text:
            return text
        snapshot = self._snapshot_aliases_and_pattern()
        if snapshot is None:
            return text
        aliases_copy, pattern = snapshot
        return pattern.sub(lambda m: aliases_copy.get(m.group(1).lower(), m.group(0)), text)

    async def shutdown(self) -> None:
        await self.save_aliases()
        await super().shutdown()
