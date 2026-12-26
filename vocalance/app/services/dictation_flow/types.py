from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from vocalance.app.events.dictation_events import DictationModifierId
from vocalance.app.services.dictation_flow.llm.amend_skills import AmendSkill


class DictationMode(StrEnum):
    INACTIVE = "inactive"
    SMART = "smart"
    TYPE = "type"
    HIDDEN = "hidden"
    AMEND = "amend"


class DictationState(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    PAUSED = "paused"
    TRANSCRIBING = "transcribing"
    PROCESSING_LLM = "processing_llm"
    SHUTTING_DOWN = "shutting_down"


class DictationSession(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    mode: DictationMode
    start_time: float
    accumulated_text: str = ""
    active_modifiers: set[DictationModifierId] = Field(default_factory=set)
    explicit_modifiers: set[DictationModifierId] = Field(default_factory=set)


class LLMSession(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    session_id: str
    raw_text: str
    agentic_prompt: str
    prompt_steps: list[str] = Field(default_factory=list)
    clipboard_text: str | None = None
    hotwords: tuple[str, ...] = ()
    skills: tuple[AmendSkill, ...] = ()
