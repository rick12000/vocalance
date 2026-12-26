import asyncio
from unittest.mock import MagicMock, patch

import pytest

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.event_bus import EventBus
from vocalance.app.events.core_events import SettingsChangedEvent
from vocalance.app.services.dictation_flow.llm.amend_skills import (
    AmendSkill,
    SkillParseError,
    build_skill_selection_messages,
    format_skill_document,
    format_skills_for_amend_system,
    parse_selected_skill_indices,
    parse_skill_document,
    resolve_selected_skills,
)
from vocalance.app.services.dictation_flow.llm.llm_service import LLMService
from vocalance.app.services.dictation_flow.skill_service import DictationSkillService
from vocalance.app.services.storage.storage_models import DictationSkill, DictationSkillsData
from vocalance.app.ui.features.dictation.skill_controller import QtSkillController

SAMPLE_SKILL_MD = (
    "---\n"
    "name: slack-update\n"
    "description: Use when formatting as a Slack update.\n"
    "---\n\n"
    "Start with TL;DR and keep it short."
)

UPDATED_SKILL_MD = (
    "---\n"
    "name: formal-email\n"
    "description: Use when writing formal emails.\n"
    "---\n\n"
    "Use a formal greeting and concise paragraphs."
)


def _make_skills() -> tuple[AmendSkill, ...]:
    return (
        AmendSkill(
            id="s1",
            name="slack-update",
            description="Use when formatting as a Slack update.",
            content="Start with TL;DR and keep it short.",
        ),
        AmendSkill(
            id="s2",
            name="formal-french",
            description="Use when translating to formal French.",
            content="Translate cleanly into formal French.",
        ),
    )


def test_parse_and_format_skill_document_round_trip():
    parsed = parse_skill_document(SAMPLE_SKILL_MD)
    assert parsed.name == "slack-update"
    assert parsed.description == "Use when formatting as a Slack update."
    assert parsed.content == "Start with TL;DR and keep it short."

    serialized = format_skill_document(parsed.name, parsed.description, parsed.content)
    reparsed = parse_skill_document(serialized)
    assert reparsed == parsed


@pytest.mark.parametrize(
    "bad_doc",
    [
        "",
        "no frontmatter here",
        "---\nname: only-name\n---\n\nsome body",
        "---\ndescription: only-desc\n---\n\nsome body",
        "---\nname: missing-body\ndescription: valid desc\n---\n\n   ",
        "---\n: [invalid yaml\n---\n\nbody",
        "---\n- item\n---\n\nbody",
    ],
)
def test_parse_skill_document_rejects_invalid_inputs(bad_doc: str):
    with pytest.raises(SkillParseError):
        parse_skill_document(bad_doc)


def test_dictation_skill_backfills_name_for_legacy_records():
    legacy = DictationSkill(
        id="legacy-1",
        description="Use when summarizing notes",
        content="Summarize cleanly.",
        created_at="2026-01-01T00:00:00",
    )
    assert legacy.name == "Use when summarizing notes"


def test_build_skill_selection_messages_contains_only_names_and_descriptions():
    skills = _make_skills()
    messages = build_skill_selection_messages("some clipboard text", "turn this into slack", skills)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    user_content = messages[1]["content"]
    assert "[1] slack-update: Use when formatting as a Slack update." in user_content
    assert "[2] formal-french: Use when translating to formal French." in user_content
    assert "Start with TL;DR" not in user_content
    assert "Translate cleanly" not in user_content
    assert "some clipboard text" in user_content
    assert "turn this into slack" in user_content


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("[1]", [1]),
        ("[2, 1, 2]", [2, 1]),
        ("[]", []),
        ('```json\n["1", 99, 0, true, 2]\n```', [1, 2]),
        ("Selected skills: [2] because it asks for French.", [2]),
        ("none", []),
        ("not json at all", []),
        ("", []),
    ],
)
def test_parse_selected_skill_indices(raw: str, expected: list[int]):
    assert parse_selected_skill_indices(raw, max_index=2) == expected


def test_resolve_and_format_selected_skills():
    skills = _make_skills()
    selected = resolve_selected_skills("[2]", skills)

    assert [s.id for s in selected] == ["s2"]
    formatted = format_skills_for_amend_system(selected)
    assert "### Active Skills" in formatted
    assert "[Skill: formal-french]" in formatted
    assert "Translate cleanly into formal French." in formatted
    assert "Start with TL;DR" not in formatted
    assert format_skills_for_amend_system([]) == ""


@pytest.mark.asyncio
async def test_skill_service_crud_and_empty_default():
    storage = MagicMock()
    stored: dict[str, DictationSkillsData] = {}

    async def fake_read(model_type):
        return stored.get("data", model_type())

    async def fake_write(data):
        stored["data"] = data
        return True

    storage.read = fake_read
    storage.write = fake_write

    event_bus = EventBus()
    loop = asyncio.get_running_loop()
    service = DictationSkillService(event_bus=event_bus, storage=storage, event_loop=loop)

    assert await service.initialize() is True
    assert service.get_skills() == []
    assert service.get_amend_skills() == ()

    assert await service.add_skill("invalid skill text") is False
    assert await service.add_skill(SAMPLE_SKILL_MD) is True

    saved = service.get_skills()
    assert len(saved) == 1
    skill_id = saved[0]["id"]
    assert saved[0]["name"] == "slack-update"
    assert saved[0]["description"] == "Use when formatting as a Slack update."
    assert saved[0]["content"] == "Start with TL;DR and keep it short."

    assert await service.update_skill(skill_id, UPDATED_SKILL_MD) is True
    updated = service.get_amend_skills()
    assert len(updated) == 1
    assert updated[0].name == "formal-email"
    assert updated[0].description == "Use when writing formal emails."
    assert updated[0].content == "Use a formal greeting and concise paragraphs."

    assert await service.delete_skill(skill_id) is True
    assert service.get_skills() == []
    assert service.get_amend_skills() == ()


def _make_config(tmp_path, provider: str = "local_endpoint") -> GlobalAppConfig:
    with patch("vocalance.app.config.app_config.get_default_user_data_root", return_value=str(tmp_path)):
        cfg = GlobalAppConfig()
    cfg.llm.provider = provider
    cfg.llm.local_endpoint_base_url = "http://127.0.0.1:11434"
    cfg.llm.local_endpoint_model = "test-model"
    return cfg


@pytest.mark.asyncio
async def test_amend_with_skills_selects_and_ingests_independently_per_request(tmp_path):
    cfg = _make_config(tmp_path, provider="local_endpoint")
    event_bus = EventBus()
    service = LLMService(event_bus=event_bus, config=cfg)
    skills = _make_skills()

    calls: list[list[dict[str, str]]] = []

    def fake_chat(base_url, model, messages, max_tokens, timeout_sec, stop=None, temperature=0.2):
        calls.append(messages)
        if len(calls) == 1:
            return "[1]"
        if len(calls) == 2:
            return "slack output"
        if len(calls) == 3:
            return "[]"
        return "plain output"

    with patch("vocalance.app.services.dictation_flow.llm.llm_service.chat_completions_sync", side_effect=fake_chat):
        first = await service.process_amend_streaming("notes", "make a slack update", skills=skills)
        second = await service.process_amend_streaming("notes", "fix grammar", skills=skills)

    assert first == "slack output"
    assert second == "plain output"
    assert len(calls) == 4
    assert "Start with TL;DR" not in calls[0][1]["content"]
    assert "Start with TL;DR" in calls[1][0]["content"]
    assert "Translate cleanly" not in calls[1][0]["content"]
    assert "Start with TL;DR" not in calls[2][1]["content"]
    assert "### Active Skills" not in calls[3][0]["content"]


@pytest.mark.asyncio
async def test_amend_with_skills_falls_back_when_selection_fails(tmp_path):
    cfg = _make_config(tmp_path, provider="local_endpoint")
    event_bus = EventBus()
    service = LLMService(event_bus=event_bus, config=cfg)
    skills = _make_skills()

    call_count = 0

    def fake_chat(base_url, model, messages, max_tokens, timeout_sec, stop=None, temperature=0.2):
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            raise RuntimeError("routing timeout")
        assert "### Active Skills" not in messages[0]["content"]
        return "fallback amend output"

    with patch("vocalance.app.services.dictation_flow.llm.llm_service.chat_completions_sync", side_effect=fake_chat):
        result = await service.process_amend_streaming("notes", "rewrite", skills=skills)

    assert result == "fallback amend output"
    assert call_count == 2


@pytest.mark.asyncio
async def test_amend_skips_skill_selection_on_shipped_provider(tmp_path):
    cfg = _make_config(tmp_path, provider="shipped")
    event_bus = EventBus()
    service = LLMService(event_bus=event_bus, config=cfg)
    skills = _make_skills()

    with (
        patch("vocalance.app.services.dictation_flow.llm.llm_service.chat_completions_sync") as mock_http,
        patch.object(service, "run_chat_completion", return_value="shipped result") as mock_run,
    ):
        result = await service.process_amend_streaming("notes", "rewrite", skills=skills)

    assert result == "shipped result"
    mock_http.assert_not_called()
    passed_messages = mock_run.call_args.kwargs["messages"]
    assert "### Active Skills" not in passed_messages[0]["content"]


def test_skill_controller_tracks_local_endpoint_setting_changes(tmp_path):
    cfg = _make_config(tmp_path, provider="shipped")
    event_bus = EventBus()
    opened: list[bool] = []
    controller = QtSkillController(event_bus, cfg, on_open_settings=lambda: opened.append(True))

    states: list[bool] = []
    controller.local_endpoint_state_changed.connect(states.append)

    assert controller.is_local_endpoint_enabled() is False

    controller.on_settings_changed(
        SettingsChangedEvent(
            updated_settings={"llm.provider": "local_endpoint"},
            all_settings={"llm": {"provider": "local_endpoint"}},
        )
    )
    controller.on_settings_changed(
        SettingsChangedEvent(
            updated_settings={"llm.provider": "shipped"},
            all_settings={"llm": {"provider": "shipped"}},
        )
    )
    assert states == [True, False]

    controller.open_settings()
    assert opened == [True]
    controller.shutdown()
