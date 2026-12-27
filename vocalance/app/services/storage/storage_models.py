from __future__ import annotations

import logging
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

from vocalance.app.config.alias_validation import is_valid_alias_text
from vocalance.app.config.command_types import AutomationCommand
from vocalance.app.config.hotkey_validation import is_valid_custom_hotkey
from vocalance.app.services.dictation_flow.hotwords import HotwordValidationError, parse_hotword_text

logger = logging.getLogger(__name__)

MAX_PROMPT_TEXT_LENGTH = 8000
MAX_ALIAS_KEY_LENGTH = 100
MAX_ALIAS_VALUE_LENGTH = 2000
MAX_SKILL_NAME_LENGTH = 100
MAX_SKILL_DESCRIPTION_LENGTH = 500
MAX_SKILL_CONTENT_LENGTH = 16000
MAX_SOUND_MAPPING_PHRASE_LENGTH = 200


class StorageData(BaseModel):
    """Base class for all storage models with versioning support."""

    version: int = Field(default=1, description="Schema version for migrations")


class Coordinate(BaseModel):
    """2D coordinate model."""

    x: int = Field(..., description="X coordinate")
    y: int = Field(..., description="Y coordinate")


class GridClickEvent(BaseModel):
    """Grid click event record."""

    x: int
    y: int
    timestamp: float
    cell_id: Optional[str] = None


class AgenticPrompt(BaseModel):
    """Agentic instruction configuration containing one or more sequential prompt steps."""

    id: str
    text: str = Field(default="", max_length=MAX_PROMPT_TEXT_LENGTH)
    steps: List[str] = Field(default_factory=list, description="Ordered prompt steps executed sequentially")
    name: str = Field(..., max_length=200)
    created_at: str
    is_default: bool = False
    system_key: Optional[str] = None
    system_canonical_name: Optional[str] = None
    system_canonical_text: Optional[str] = None
    system_canonical_steps: Optional[List[str]] = None

    @model_validator(mode="after")
    def normalize_steps_and_text(self) -> "AgenticPrompt":
        cleaned_steps = [step.strip() for step in self.steps if step and step.strip()]
        for idx, step in enumerate(cleaned_steps):
            if len(step) > MAX_PROMPT_TEXT_LENGTH:
                raise ValueError(f"Prompt step {idx + 1} exceeds {MAX_PROMPT_TEXT_LENGTH} characters")

        if cleaned_steps:
            self.steps = cleaned_steps
            joined = "\n\n".join(cleaned_steps)
            self.text = joined[:MAX_PROMPT_TEXT_LENGTH]
        elif self.text.strip():
            trimmed = self.text.strip()
            self.text = trimmed
            self.steps = [trimmed]
        else:
            self.steps = []
        return self

    def get_steps(self) -> List[str]:
        """Return ordered non-empty prompt steps for sequential execution."""
        if self.steps:
            return list(self.steps)
        trimmed = self.text.strip()
        return [trimmed] if trimmed else []


MarkAction = Literal["click", "hover"]
MARK_ACTION_CLICK: MarkAction = "click"
MARK_ACTION_HOVER: MarkAction = "hover"
DEFAULT_MARK_ACTION: MarkAction = MARK_ACTION_CLICK


class MarksData(StorageData):
    """Storage model for mark coordinates and per-mark execution actions."""

    marks: Dict[str, Coordinate] = Field(default_factory=dict, description="Map of mark name to coordinate")
    actions: Dict[str, MarkAction] = Field(
        default_factory=dict,
        description="Optional per-mark action override ('click' or 'hover'); defaults to 'click'",
    )


class AppUserConfigDocument(StorageData):
    """Canonical on-disk user configuration (UI-only overrides)."""

    overrides: Dict[str, Dict[str, Any]] = Field(default_factory=dict, description="Sparse overrides merged onto GlobalAppConfig")


class CommandsData(StorageData):
    """Storage model for custom commands and phrase overrides."""

    custom_commands: Dict[str, AutomationCommand] = Field(
        default_factory=dict, description="User-defined custom commands mapped by phrase"
    )
    phrase_overrides: Dict[str, str] = Field(default_factory=dict, description="Phrase overrides for default commands")

    @model_validator(mode="after")
    def filter_invalid_custom_commands(self) -> "CommandsData":
        valid: Dict[str, AutomationCommand] = {}
        for phrase, cmd in self.custom_commands.items():
            if cmd.action_type == "hotkey" and is_valid_custom_hotkey(cmd.action_value):
                valid[phrase] = cmd
            else:
                logger.warning(
                    "Security: dropping command %r on load — action_type=%r action_value=%r failed validation",
                    phrase,
                    cmd.action_type,
                    cmd.action_value,
                )
        self.custom_commands = valid
        return self


class GridClicksData(StorageData):
    """Storage model for grid click history."""

    clicks: List[GridClickEvent] = Field(default_factory=list, description="History of grid click events")


class AgenticPromptsData(StorageData):
    """Storage model for agentic prompts."""

    prompts: List[AgenticPrompt] = Field(default_factory=list, description="List of agentic prompt configurations")
    current_prompt_id: Optional[str] = Field(default=None, description="ID of currently active prompt")


class SoundMappingsData(StorageData):
    """Storage model for sound recognition mappings."""

    mappings: Dict[str, str] = Field(default_factory=dict, description="Map of sound name to action/command")

    @field_validator("mappings")
    @classmethod
    def validate_mapping_lengths(cls, value: Dict[str, str]) -> Dict[str, str]:
        for key, phrase in value.items():
            if len(phrase) > MAX_SOUND_MAPPING_PHRASE_LENGTH:
                raise ValueError(f"Sound mapping phrase for '{key}' exceeds {MAX_SOUND_MAPPING_PHRASE_LENGTH} characters")
        return value


class DictationHotwordData(StorageData):
    """Ordered hotwords biased during the next dictation session."""

    hotwords: List[str] = Field(default_factory=list, description="One hotword per entry, case preserved")

    @field_validator("hotwords")
    @classmethod
    def validate_hotwords(cls, value: List[str]) -> List[str]:
        try:
            return parse_hotword_text("\n".join(value))
        except HotwordValidationError as exc:
            raise ValueError(str(exc)) from exc


class DictationSkill(BaseModel):
    """User-defined skill loaded into Amend mode when a local endpoint is active."""

    id: str
    name: str = Field(default="", max_length=MAX_SKILL_NAME_LENGTH)
    description: str = Field(..., max_length=MAX_SKILL_DESCRIPTION_LENGTH)
    content: str = Field(..., max_length=MAX_SKILL_CONTENT_LENGTH)
    created_at: str

    @field_validator("description", "content")
    @classmethod
    def require_non_empty(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Skill description and content must not be empty")
        return trimmed

    @model_validator(mode="after")
    def ensure_name(self) -> "DictationSkill":
        trimmed = self.name.strip()
        if not trimmed:
            # Backward compatibility for skills created before the name field existed.
            trimmed = self.description[:MAX_SKILL_NAME_LENGTH].strip()
        self.name = trimmed
        return self


class DictationSkillsData(StorageData):
    """Storage model for user-defined Amend skills (empty by default)."""

    skills: List[DictationSkill] = Field(default_factory=list, description="List of user-defined Amend skills")


class DictationAliasData(StorageData):
    """Storage model for dictation alias substitutions.

    Maps activation phrases to substitution text. During dictation,
    'insert {key}' patterns are replaced with the corresponding value.
    """

    aliases: Dict[str, str] = Field(default_factory=dict, description="Map of activation phrase to substitution text")

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, value: Dict[str, str]) -> Dict[str, str]:
        for key, text in value.items():
            if len(key) > MAX_ALIAS_KEY_LENGTH:
                raise ValueError(f"Alias key '{key[:40]}...' exceeds {MAX_ALIAS_KEY_LENGTH} characters")
            if len(text) > MAX_ALIAS_VALUE_LENGTH:
                raise ValueError(f"Alias value for '{key}' exceeds {MAX_ALIAS_VALUE_LENGTH} characters")
            if not is_valid_alias_text(key) or not is_valid_alias_text(text):
                raise ValueError(f"Alias '{key}' contains characters that are not permitted")
        return value
