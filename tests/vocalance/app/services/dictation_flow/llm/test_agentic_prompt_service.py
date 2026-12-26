from datetime import datetime

import pytest

from vocalance.app.events.dictation_events import AgenticPromptUiOperationEvent
from vocalance.app.services.dictation_flow.llm import llm_service as llm_service_mod
from vocalance.app.services.dictation_flow.llm.agentic_prompt_service import (
    CLARITY_FORMAT_PROMPT,
    CLARITY_FORMAT_PROMPT_STEPS,
    DEFAULT_PROMPT,
    DEFAULT_PROMPT_NAME,
    DEFAULT_PROMPT_STEPS,
    EMAIL_FORMAT_PROMPT_STEPS,
    NON_NEGOTIABLE_CONSTRAINTS,
    NUMBERS_AND_DATES_BRIEF,
    SYSTEM_PROMPTS,
    AgenticPromptService,
)
from vocalance.app.services.dictation_flow.llm.dictation_messages import (
    DICTATION_SYSTEM_STUB,
    TRANSCRIPT_BEGIN,
    TRANSCRIPT_END,
)
from vocalance.app.services.dictation_flow.llm.formatter_output_rules import OUTPUT_SLOP_AND_FORMATTING_RULE
from vocalance.app.services.dictation_flow.llm.llm_service import AMEND_SYSTEM_BASE
from vocalance.app.services.storage.storage_models import AgenticPrompt, AgenticPromptsData


def test_shipped_prompts_share_non_negotiable_constraints():
    all_steps = [
        *DEFAULT_PROMPT_STEPS,
        *(step for spec in SYSTEM_PROMPTS for step in spec.steps),
    ]
    for step_text in all_steps:
        assert NON_NEGOTIABLE_CONSTRAINTS in step_text
        assert "Your only task" in step_text


def test_shipped_prompts_are_split_into_sequential_steps():
    assert len(DEFAULT_PROMPT_STEPS) == 2
    assert len(EMAIL_FORMAT_PROMPT_STEPS) == 2
    assert len(CLARITY_FORMAT_PROMPT_STEPS) == 3


def test_clarity_allows_reorder_default_does_not():
    assert "reorder and rephrase for clarity" in CLARITY_FORMAT_PROMPT
    assert "Do not summarize, change style, or reorder ideas" in DEFAULT_PROMPT


def test_default_and_clarity_share_numbers_and_differ_on_fidelity():
    assert NUMBERS_AND_DATES_BRIEF.strip() in DEFAULT_PROMPT
    assert NUMBERS_AND_DATES_BRIEF.strip() in CLARITY_FORMAT_PROMPT
    assert "High-fidelity" in DEFAULT_PROMPT
    assert "Actively structure" in CLARITY_FORMAT_PROMPT


def test_shipped_prompts_avoid_semicolons_and_em_dashes():
    all_steps = [
        *DEFAULT_PROMPT_STEPS,
        *(step for spec in SYSTEM_PROMPTS for step in spec.steps),
    ]
    for step_text in all_steps:
        assert ";" not in step_text
        assert "—" not in step_text
        assert "–" not in step_text


def test_agentic_prompt_backward_compat_single_text_and_multi_step():
    legacy = AgenticPrompt(id="p1", text="  single step  ", name="Legacy", created_at=datetime.now().isoformat())
    assert legacy.get_steps() == ["single step"]
    assert legacy.steps == ["single step"]

    multi = AgenticPrompt(
        id="p2",
        name="Multi",
        steps=["  step one  ", "", "  step two  "],
        created_at=datetime.now().isoformat(),
    )
    assert multi.get_steps() == ["step one", "step two"]
    assert "step one" in multi.text and "step two" in multi.text


async def test_add_edit_and_select_multi_step_instruction(agentic_prompt_service):
    pid = await agentic_prompt_service.add_prompt(name="Pipeline", steps=["  clean  ", "  format  "])
    added = next(p for p in agentic_prompt_service.get_all_prompts() if p.id == pid)
    assert added.get_steps() == ["clean", "format"]

    assert agentic_prompt_service.set_current_prompt(pid) is True
    assert agentic_prompt_service.get_prompt_steps_for_inference() == ["clean", "format"]

    assert await agentic_prompt_service.edit_prompt(pid, "Pipeline v2", steps=["one", "two", "three"]) is True
    edited = next(p for p in agentic_prompt_service.get_all_prompts() if p.id == pid)
    assert edited.name == "Pipeline v2"
    assert edited.get_steps() == ["one", "two", "three"]


async def test_llm_service_runs_sequential_steps_with_single_load(llm_service, monkeypatch):
    load_count = 0
    dispose_count = 0
    seen_inputs = []

    monkeypatch.setattr(llm_service.model_downloader, "model_bundle_complete", lambda _fns: True)
    monkeypatch.setattr(llm_service.model_downloader, "get_model_path", lambda _fn: __file__)

    def fake_load(path, spec):
        nonlocal load_count
        load_count += 1
        return object()

    async def fake_dispose():
        nonlocal dispose_count
        dispose_count += 1

    async def fake_stream(messages, stop=None):
        user_msg = messages[1]["content"]
        seen_inputs.append(user_msg)
        if "STEP_ONE" in user_msg:
            yield "after step one"
        elif "STEP_TWO" in user_msg:
            yield "after step two"
        else:
            yield "unexpected"

    monkeypatch.setattr(llm_service, "load_model", fake_load)
    monkeypatch.setattr(llm_service, "dispose_loaded_model", fake_dispose)
    monkeypatch.setattr(llm_service, "generate_streaming", fake_stream)

    result = await llm_service.process_dictation_streaming(
        raw_text="raw speech",
        agentic_prompt="STEP_ONE\n\nSTEP_TWO",
        stream_session_id="sess-1",
        prompt_steps=["STEP_ONE", "STEP_TWO"],
    )

    assert result == "after step two"
    assert load_count == 1
    assert dispose_count == 1
    assert len(seen_inputs) == 2
    assert "raw speech" in seen_inputs[0]
    assert "after step one" in seen_inputs[1]


async def test_llm_service_runs_sequential_steps_on_local_endpoint(llm_service, monkeypatch):
    llm_service.config.llm.provider = "local_endpoint"
    llm_service.config.llm.local_endpoint_base_url = "http://127.0.0.1:11434/v1"
    llm_service.config.llm.local_endpoint_model = "local-test-model"

    calls = []

    def fake_chat_completions_sync(base_url, model, messages, max_tokens, timeout_sec, stop):
        user_msg = messages[1]["content"]
        calls.append(user_msg)
        if "FIRST" in user_msg:
            return "cleaned text"
        if "SECOND" in user_msg:
            return "formatted text"
        return "unexpected"

    monkeypatch.setattr(llm_service_mod, "chat_completions_sync", fake_chat_completions_sync)

    result = await llm_service.process_dictation_streaming(
        raw_text="uh raw text",
        agentic_prompt="FIRST\n\nSECOND",
        stream_session_id="sess-2",
        prompt_steps=["FIRST", "SECOND"],
    )

    assert result == "formatted text"
    assert len(calls) == 2
    assert "uh raw text" in calls[0]
    assert "cleaned text" in calls[1]


async def test_initialize_creates_single_default(agentic_prompt_service):
    defaults = [p for p in agentic_prompt_service.get_all_prompts() if p.is_default]
    assert len(defaults) == 1
    assert agentic_prompt_service.current_prompt_id == defaults[0].id


async def test_initialize_creates_system_prompts(agentic_prompt_service):
    system_prompts = [p for p in agentic_prompt_service.get_all_prompts() if p.system_key is not None]
    assert len(system_prompts) == 2
    keys = {p.system_key for p in system_prompts}
    assert keys == {"email_format", "clarity_format"}


async def test_initialize_syncs_stale_default_name(mock_event_bus, app_config, agentic_prompts_storage):
    existing = AgenticPrompt(id="d1", text="x", name="Old Default", created_at=datetime.now().isoformat(), is_default=True)
    agentic_prompts_storage.read.return_value = AgenticPromptsData(prompts=[existing], current_prompt_id="d1")

    service = AgenticPromptService(event_bus=mock_event_bus, config=app_config, storage=agentic_prompts_storage)
    await service.initialize()

    defaults = [p for p in service.get_all_prompts() if p.is_default]
    assert defaults[0].name == DEFAULT_PROMPT_NAME


async def test_ensure_system_prompts_syncs_stale_name(mock_event_bus, app_config, agentic_prompts_storage):
    default = AgenticPrompt(id="d1", text="x", name=DEFAULT_PROMPT_NAME, created_at=datetime.now().isoformat(), is_default=True)
    stale_email = AgenticPrompt(
        id="e1",
        text="old",
        name="Old Email Name",
        created_at=datetime.now().isoformat(),
        system_key="email_format",
        system_canonical_name="Old Email Name",
    )
    agentic_prompts_storage.read.return_value = AgenticPromptsData(prompts=[default, stale_email], current_prompt_id="d1")

    service = AgenticPromptService(event_bus=mock_event_bus, config=app_config, storage=agentic_prompts_storage)
    await service.initialize()

    email = next(p for p in service.get_all_prompts() if p.system_key == "email_format")
    assert email.name == "Email Formatter"


async def test_ensure_system_prompts_preserves_user_customised_name(mock_event_bus, app_config, agentic_prompts_storage):
    default = AgenticPrompt(id="d1", text="x", name=DEFAULT_PROMPT_NAME, created_at=datetime.now().isoformat(), is_default=True)
    custom_email = AgenticPrompt(
        id="e1",
        text="custom",
        name="My Email Style",
        created_at=datetime.now().isoformat(),
        system_key="email_format",
        system_canonical_name="Email Formatter",
    )
    agentic_prompts_storage.read.return_value = AgenticPromptsData(prompts=[default, custom_email], current_prompt_id="d1")

    service = AgenticPromptService(event_bus=mock_event_bus, config=app_config, storage=agentic_prompts_storage)
    await service.initialize()

    email = next(p for p in service.get_all_prompts() if p.system_key == "email_format")
    assert email.name == "My Email Style"


async def test_initialize_does_not_duplicate_system_prompts(mock_event_bus, app_config, agentic_prompts_storage):
    default = AgenticPrompt(id="d1", text="x", name=DEFAULT_PROMPT_NAME, created_at=datetime.now().isoformat(), is_default=True)
    email = AgenticPrompt(
        id="e1",
        text="e",
        name="Email Formatter",
        created_at=datetime.now().isoformat(),
        system_key="email_format",
        system_canonical_name="Email Formatter",
        system_canonical_text="e",
    )
    agentic_prompts_storage.read.return_value = AgenticPromptsData(prompts=[default, email], current_prompt_id="d1")

    service = AgenticPromptService(event_bus=mock_event_bus, config=app_config, storage=agentic_prompts_storage)
    await service.initialize()
    await service.initialize()

    system_prompts = [p for p in service.get_all_prompts() if p.system_key is not None]
    assert len(system_prompts) == 2


async def test_add_prompt_trims_and_stores(agentic_prompt_service):
    before = len(agentic_prompt_service.get_all_prompts())

    pid = await agentic_prompt_service.add_prompt("  hello  ", "  Greeting  ")

    prompts = agentic_prompt_service.get_all_prompts()
    assert len(prompts) == before + 1
    added = next(p for p in prompts if p.id == pid)
    assert added.text == "hello"
    assert added.name == "Greeting"


async def test_delete_current_prompt_reassigns_selection(agentic_prompt_service):
    pid = await agentic_prompt_service.add_prompt("text", "name")
    agentic_prompt_service.set_current_prompt(pid)

    result = await agentic_prompt_service.delete_prompt(pid)

    assert result is True
    assert pid not in [p.id for p in agentic_prompt_service.get_all_prompts()]
    assert agentic_prompt_service.current_prompt_id != pid
    assert agentic_prompt_service.current_prompt_id in agentic_prompt_service.prompts


async def test_delete_rejects_default_and_unknown(agentic_prompt_service):
    default = agentic_prompt_service.get_default_prompt()
    before = len(agentic_prompt_service.get_all_prompts())

    assert await agentic_prompt_service.delete_prompt(default.id) is False
    assert await agentic_prompt_service.delete_prompt("missing") is False
    assert len(agentic_prompt_service.get_all_prompts()) == before


async def test_delete_rejects_system_prompt(agentic_prompt_service):
    system_prompt = next(p for p in agentic_prompt_service.get_all_prompts() if p.system_key is not None)
    before = len(agentic_prompt_service.get_all_prompts())

    assert await agentic_prompt_service.delete_prompt(system_prompt.id) is False
    assert len(agentic_prompt_service.get_all_prompts()) == before


async def test_edit_prompt_trims_and_updates(agentic_prompt_service):
    pid = await agentic_prompt_service.add_prompt("old", "Old")

    result = await agentic_prompt_service.edit_prompt(pid, "  New  ", "  New text  ")

    assert result is True
    edited = next(p for p in agentic_prompt_service.get_all_prompts() if p.id == pid)
    assert edited.name == "New"
    assert edited.text == "New text"


async def test_edit_rejects_default_and_unknown(agentic_prompt_service):
    default = agentic_prompt_service.get_default_prompt()

    assert await agentic_prompt_service.edit_prompt(default.id, "x", "y") is False
    assert await agentic_prompt_service.edit_prompt("missing", "x", "y") is False
    assert agentic_prompt_service.get_default_prompt().text != "y"


async def test_edit_allows_system_prompt(agentic_prompt_service):
    system_prompt = next(p for p in agentic_prompt_service.get_all_prompts() if p.system_key is not None)

    result = await agentic_prompt_service.edit_prompt(system_prompt.id, "New Name", "New text")

    assert result is True
    updated = next(p for p in agentic_prompt_service.get_all_prompts() if p.id == system_prompt.id)
    assert updated.name == "New Name"
    assert updated.text == "New text"


async def test_set_current_selects_existing_and_rejects_unknown(agentic_prompt_service):
    pid = await agentic_prompt_service.add_prompt("body", "Name")

    assert agentic_prompt_service.set_current_prompt(pid) is True
    assert agentic_prompt_service.get_current_prompt() == "body"
    assert agentic_prompt_service.set_current_prompt("missing") is False
    assert agentic_prompt_service.current_prompt_id == pid


async def test_ui_operation_routes_add_select_delete(agentic_prompt_service):
    await agentic_prompt_service.handle_agentic_prompt_ui_operation(
        AgenticPromptUiOperationEvent(op="add", prompt_text="hi", name="Custom")
    )
    custom = next(p for p in agentic_prompt_service.get_all_prompts() if p.name == "Custom")

    await agentic_prompt_service.handle_agentic_prompt_ui_operation(
        AgenticPromptUiOperationEvent(op="select", prompt_id=custom.id)
    )
    assert agentic_prompt_service.current_prompt_id == custom.id

    await agentic_prompt_service.handle_agentic_prompt_ui_operation(
        AgenticPromptUiOperationEvent(op="delete", prompt_id=custom.id)
    )
    assert custom.id not in [p.id for p in agentic_prompt_service.get_all_prompts()]


@pytest.mark.parametrize("extra", ["", "Formatter rules here"])
def test_build_messages_puts_rules_and_transcript_in_user(llm_service, extra):
    messages = llm_service.build_messages(extra, "raw input")

    assert len(messages) == 2
    assert DICTATION_SYSTEM_STUB in messages[0]["content"]
    assert OUTPUT_SLOP_AND_FORMATTING_RULE in messages[0]["content"]
    user = messages[1]["content"]
    assert TRANSCRIPT_BEGIN in user
    assert TRANSCRIPT_END in user
    assert "raw input" in user
    if extra:
        assert extra in user
    else:
        assert DEFAULT_PROMPT in user


async def test_ensure_default_prompt_syncs_text_from_code(mock_event_bus, app_config, agentic_prompts_storage):
    stale = AgenticPrompt(
        id="d1",
        text="old bundled default prompt",
        name=DEFAULT_PROMPT_NAME,
        created_at=datetime.now().isoformat(),
        is_default=True,
    )
    agentic_prompts_storage.read.return_value = AgenticPromptsData(prompts=[stale], current_prompt_id="d1")

    service = AgenticPromptService(event_bus=mock_event_bus, config=app_config, storage=agentic_prompts_storage)
    await service.initialize()

    assert service.get_default_prompt().text == service.default_prompt_text


def test_build_amend_messages_uses_only_dedicated_system_prompt(llm_service):
    messages = llm_service.build_amend_messages("CLIP CONTENT", "SPOKEN PROMPT")

    assert len(messages) == 2
    system = messages[0]["content"]
    assert system == f"{AMEND_SYSTEM_BASE}\n\n{OUTPUT_SLOP_AND_FORMATTING_RULE}"
    user = messages[1]["content"]
    assert "CLIP CONTENT" in user
    assert "SPOKEN PROMPT" in user


@pytest.mark.asyncio
async def test_process_amend_streaming_uses_single_pass_amend_messages(llm_service):
    captured = {}

    async def fake_run_chat_completion(messages, fallback_text, agentic_prompt, stream_session_id):
        captured["messages"] = messages
        captured["fallback_text"] = fallback_text
        captured["agentic_prompt"] = agentic_prompt
        captured["stream_session_id"] = stream_session_id
        return "AMENDED"

    llm_service.run_chat_completion = fake_run_chat_completion

    result = await llm_service.process_amend_streaming(
        clipboard_text="CLIP CONTENT",
        spoken_prompt="SPOKEN PROMPT",
        stream_session_id="sid-1",
    )

    assert result == "AMENDED"
    assert captured["fallback_text"] == "SPOKEN PROMPT"
    assert captured["agentic_prompt"] == ""
    assert captured["stream_session_id"] == "sid-1"
    system = captured["messages"][0]["content"]
    assert system == f"{AMEND_SYSTEM_BASE}\n\n{OUTPUT_SLOP_AND_FORMATTING_RULE}"
