from typing import Any, Dict, List, Literal, Optional, Union

from pydantic import Field

from vocalance.app.events.base_event import BaseEvent

DictationModifierId = Literal[
    "upper",
    "capitals",
    "camel",
    "snake",
    "spelling",
    "kebab",
    "diminish",
    "strip",
    "numeral",
]


class DictationStatusChangedEvent(BaseEvent):
    """Event fired when dictation status changes for UI synchronization."""

    is_active: bool = Field(description="Whether dictation is currently active")
    mode: Literal["inactive", "type", "smart", "hidden", "amend"] = Field(description="Current dictation mode")
    show_ui: bool = Field(default=False, description="Whether to show the dictation UI indicator")
    stop_command: Optional[str] = Field(default=None, description="The command to stop this dictation mode")


class DictationModeDisableOthersEvent(BaseEvent):
    """Event fired to disable other speech/sound processing during dictation."""

    dictation_mode_active: bool = Field(description="Whether dictation mode is active, disabling other processing")
    dictation_mode: Literal["inactive", "type", "smart", "hidden", "amend"]


class DictationSessionEvent(BaseEvent):
    """Event fired when a dictation session starts, transcribes, or stops."""

    mode: Literal["smart", "type", "hidden", "amend"] = Field(description="Which dictation mode is transitioning")
    state: Literal["started", "transcribing", "stopped"] = Field(description="Session lifecycle state")
    raw_text: Optional[str] = Field(default=None, description="Raw text before LLM (for smart/amend stopped)")
    accumulated_text: Optional[str] = Field(
        default=None,
        description="Accumulated text to be pasted (for type/hidden stopped)",
    )


class LLMProcessingStartedEvent(BaseEvent):
    """Event fired when LLM processing begins."""

    raw_text: str = Field(description="Raw dictated text to be processed")
    agentic_prompt: str = Field(description="The agentic prompt being used")
    prompt_steps: List[str] = Field(default_factory=list, description="Sequential prompt steps being executed")
    session_id: Optional[str] = Field(
        default=None,
        description="LLM session identifier for correlating ready/token events",
    )


class LLMProcessingCompletedEvent(BaseEvent):
    """Event fired when LLM processing is completed."""

    processed_text: str = Field(description="LLM processed text")
    agentic_prompt: str = Field(description="The agentic prompt that was used")
    prompt_steps: List[str] = Field(default_factory=list, description="Sequential prompt steps that were executed")


class LLMProcessingFailedEvent(BaseEvent):
    """Event published when LLM processing fails."""

    error_message: str = Field(description="Error message describing what went wrong")
    original_text: str = Field(description="Original text that failed to process")


class LLMTokenGeneratedEvent(BaseEvent):
    """Event fired when a token is generated during LLM streaming."""

    token: str = Field(description="The generated token from LLM streaming")
    session_id: str = Field(description="Matches LLMProcessingStartedEvent.session_id for UI correlation")


class SmartDictationRemoveCharactersEvent(BaseEvent):
    """Event fired when characters should be removed from smart dictation UI."""

    count: int = Field(description="Number of characters to remove from end of dictation text")


class LLMProcessingReadyEvent(BaseEvent):
    """Event fired when UI is ready to receive LLM tokens."""

    session_id: str = Field(description="Session ID to match processing requests")


class AgenticPromptUpdatedEvent(BaseEvent):
    """Event fired when the current agentic prompt is updated."""

    prompt: str = Field(description="The new agentic prompt")
    prompt_id: str = Field(description="Unique identifier for the prompt")
    steps: List[str] = Field(default_factory=list, description="Sequential prompt steps for the active instruction")


class AgenticPromptListUpdatedEvent(BaseEvent):
    """Event fired when the list of agentic prompts is updated."""

    prompts: List[Dict[str, Any]] = Field(description="List of available agentic prompts with their metadata")


class DictationAliasListUpdatedEvent(BaseEvent):
    """Event fired when the dictation alias list is updated."""

    aliases: Dict[str, str] = Field(description="Current alias mappings (key -> substitution)")


AgenticPromptUiOp = Literal["add", "select", "delete", "edit", "publish_state"]


class AgenticPromptUiOperationEvent(BaseEvent):
    """UI-originated agentic prompt mutations; handled by ``AgenticPromptService``."""

    op: AgenticPromptUiOp
    name: str = ""
    prompt_text: str = ""
    prompt_id: str = ""
    text: str = ""
    steps: List[str] = Field(default_factory=list)


DictationAliasUiOp = Literal["add", "update", "delete", "refresh_list"]


class DictationAliasUiOperationEvent(BaseEvent):
    """UI-originated dictation alias mutations; handled by ``DictationAliasService``."""

    op: DictationAliasUiOp
    key: str = ""
    value: str = ""


class DictationHotwordListUpdatedEvent(BaseEvent):
    """Published when the saved hotword list changes."""

    hotwords: List[str] = Field(default_factory=list, description="Hotwords in editor order")


class DictationHotwordSaveFailedEvent(BaseEvent):
    """Published when a hotword save is rejected and storage is left unchanged."""

    message: str = Field(description="Why the hotword list was not saved")


DictationHotwordUiOp = Literal["save", "refresh_list"]


class DictationHotwordUiOperationEvent(BaseEvent):
    """UI-originated hotword edits; handled by ``DictationHotwordService``."""

    op: DictationHotwordUiOp
    text: str = ""


class DictationSkillListUpdatedEvent(BaseEvent):
    """Published when the saved Amend skills list changes."""

    skills: List[Dict[str, Any]] = Field(
        default_factory=list,
        description="Saved skills with id, name, description, content, created_at",
    )


class DictationSkillSaveFailedEvent(BaseEvent):
    """Published when a skill add/update is rejected and storage is left unchanged."""

    message: str = Field(description="Why the skill was not saved")


DictationSkillUiOp = Literal["add", "update", "delete", "refresh_list"]


class DictationSkillUiOperationEvent(BaseEvent):
    """UI-originated skill mutations; handled by ``DictationSkillService``."""

    op: DictationSkillUiOp
    skill_id: str = ""
    raw_text: str = ""


class DictationStopWordDetectedEvent(BaseEvent):
    """Event fired when the dictation stop word is detected."""

    mode: Literal["type", "smart", "hidden", "amend"] = Field(description="Current dictation mode")


class DictationPausedStateEvent(BaseEvent):
    """Event fired when an active dictation session enters or exits the paused state."""

    is_paused: bool = Field(description="True when entering paused state, False when resuming recording")
    mode: Literal["type", "smart", "hidden", "amend"] = Field(description="Active dictation mode")


DictationControlAction = Union[Literal["stop", "pause"], DictationModifierId]


class DictationModifierStateChangedEvent(BaseEvent):
    """Published when the active dictation modifier is toggled, switched, or cleared."""

    active: bool = Field(description="True when a modifier is now active")
    active_modifiers: set[DictationModifierId] = Field(default_factory=set, description="Active modifiers, if any")
    display_label: str = Field(default="", description="Human-readable label for the chip, e.g. 'Upper'")


class DictationControlEvent(BaseEvent):
    """Published by parallel dictation-control recognition when stop, pause, or a modifier is spoken."""

    action: DictationControlAction = Field(description="Control action to execute")
    phrase: str = Field(default="", description="Matched control phrase")
    start_ts: Optional[float] = Field(default=None, description="Wall-clock start timestamp of the spoken control audio")
    end_ts: Optional[float] = Field(default=None, description="Wall-clock end timestamp of the spoken control audio")
