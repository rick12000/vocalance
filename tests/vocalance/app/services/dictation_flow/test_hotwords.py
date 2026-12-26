import pytest

from vocalance.app.services.dictation_flow.hotwords import (
    HotwordValidationError,
    apply_hotword_corrections,
    format_hotwords_prompt_suffix,
    parse_hotword_text,
)
from vocalance.app.services.storage.storage_models import DictationHotwordData


def test_parse_hotword_text_keeps_case_phrases_and_symbols():
    assert parse_hotword_text("API\n\n  Api  \nAPI\nReact Server Components\nCI/CD\nC++\n") == [
        "API",
        "Api",
        "React Server Components",
        "CI/CD",
        "C++",
    ]


def test_parse_hotword_text_collapses_internal_whitespace():
    assert parse_hotword_text("  react   server\tcomponents  ") == ["react server components"]


def test_parse_hotword_text_rejects_too_long_entry():
    with pytest.raises(HotwordValidationError):
        parse_hotword_text("x" * 81)


def test_parse_hotword_text_rejects_more_than_500():
    text = "\n".join(f"w{i}" for i in range(501))
    with pytest.raises(HotwordValidationError):
        parse_hotword_text(text)


def test_hotword_storage_model_allows_multi_word_phrases():
    data = DictationHotwordData(hotwords=["React Server Components", "PostgreSQL", "CI/CD"])
    assert data.hotwords == ["React Server Components", "PostgreSQL", "CI/CD"]


def test_apply_hotword_corrections_prefers_longer_phrases_and_preserves_boundaries():
    text = "we use react server components with postgresql and ci/cd plus apim"
    corrected = apply_hotword_corrections(text, ["API", "React Server Components", "PostgreSQL", "CI/CD"])
    assert corrected == "we use React Server Components with PostgreSQL and CI/CD plus apim"


def test_format_hotwords_prompt_suffix():
    assert format_hotwords_prompt_suffix([]) == ""
    assert (
        format_hotwords_prompt_suffix(["PostgreSQL", "FastAPI"])
        == "\n\nCustom Dictionary (use these exact spellings when they appear in the text): PostgreSQL, FastAPI"
    )


async def test_save_text_persists_normalized_phrases(dictation_hotword_service):
    saved = await dictation_hotword_service.save_text("Zynthara\nZynthara\nReact Server Components")

    assert saved is True
    assert dictation_hotword_service.get_hotwords() == ["Zynthara", "React Server Components"]
    dictation_hotword_service.storage.write.assert_called_once()


async def test_save_text_keeps_storage_when_line_is_invalid(dictation_hotword_service):
    await dictation_hotword_service.save_text("API")
    dictation_hotword_service.storage.write.reset_mock()

    saved = await dictation_hotword_service.save_text("API\n" + "x" * 81)

    assert saved is False
    assert dictation_hotword_service.get_hotwords() == ["API"]
    dictation_hotword_service.storage.write.assert_not_called()


async def test_hotword_service_helpers(dictation_hotword_service):
    dictation_hotword_service.hotwords = ["PostgreSQL", "React Server Components"]

    assert dictation_hotword_service.apply_corrections("using postgresql and react server components") == (
        "using PostgreSQL and React Server Components"
    )
    assert "PostgreSQL, React Server Components" in dictation_hotword_service.llm_prompt_suffix()
