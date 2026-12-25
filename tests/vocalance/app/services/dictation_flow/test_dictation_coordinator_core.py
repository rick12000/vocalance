import asyncio
from unittest.mock import AsyncMock

import pytest
from conftest import skip_if_headless

skip_if_headless()

from vocalance.app.services.dictation_flow.dictation_coordinator import DictationSegmentPipeline, substitute_alias_placeholders
from vocalance.app.services.dictation_flow.span_transcript import Span
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState


@pytest.mark.parametrize(
    "from_state,to_state",
    [
        (DictationState.IDLE, DictationState.PROCESSING_LLM),
        (DictationState.PROCESSING_LLM, DictationState.RECORDING),
        (DictationState.SHUTTING_DOWN, DictationState.IDLE),
        (DictationState.SHUTTING_DOWN, DictationState.RECORDING),
    ],
)
def test_set_state_rejects_invalid_transition(dictation_coordinator, from_state, to_state):
    dictation_coordinator.current_state = from_state
    with pytest.raises(ValueError):
        dictation_coordinator.set_state(to_state)


@pytest.mark.parametrize(
    "from_state,to_state",
    [
        (DictationState.IDLE, DictationState.RECORDING),
        (DictationState.IDLE, DictationState.SHUTTING_DOWN),
        (DictationState.RECORDING, DictationState.PROCESSING_LLM),
        (DictationState.RECORDING, DictationState.IDLE),
        (DictationState.PROCESSING_LLM, DictationState.IDLE),
    ],
)
def test_set_state_accepts_valid_transition(dictation_coordinator, from_state, to_state):
    dictation_coordinator.current_state = from_state
    dictation_coordinator.set_state(to_state)
    assert dictation_coordinator.current_state == to_state


@pytest.mark.parametrize(
    "text,alias_map,expected",
    [
        ("say vocalancealias0 now", {"vocalancealias0": "hello world"}, "say hello world now"),
        ("say VOCALANCEALIAS0 now", {"vocalancealias0": "hello world"}, "say hello world now"),
        ("a vocalancealias0 b vocalancealias1", {"vocalancealias0": "x", "vocalancealias1": "y"}, "a x b y"),
        ("nothing here", {}, "nothing here"),
    ],
)
def test_substitute_alias_placeholders(text, alias_map, expected):
    assert substitute_alias_placeholders(text, alias_map) == expected


@pytest.mark.parametrize("noise", ["?", ".", "  ", "！"])
def test_segment_pipeline_drops_noise(noop_alias_service, noise):
    pipeline = DictationSegmentPipeline(noop_alias_service)
    assert pipeline.prepare(noise, Span(), "") == ""


def test_segment_pipeline_processes_real_text(noop_alias_service):
    pipeline = DictationSegmentPipeline(noop_alias_service)
    assert pipeline.prepare("green type strip", Span(), "") == "green type strip"


def test_type_committed_text_is_held_until_stop(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    coordinator.current_state = DictationState.RECORDING
    coordinator.current_session = DictationSession(
        session_id="s",
        mode=DictationMode.TYPE,
        start_time=0.0,
        active_modifiers={"strip", "diminish"},
    )
    coordinator.text_service.input_text = AsyncMock()
    coordinator.asr.transcript.reset({"strip", "diminish"})

    asyncio.run(coordinator.asr.on_transcript([(0, "Hello there.")], []))

    coordinator.text_service.input_text.assert_not_called()
    assert coordinator.asr.transcript.render(end=None) == "hello there"
    assert coordinator.current_session.accumulated_text == "hello there"


@pytest.mark.parametrize("mode", [DictationMode.TYPE, DictationMode.HIDDEN, DictationMode.VISUAL])
def test_stop_pastes_the_full_transcript_once(dictation_coordinator, mode):
    coordinator = dictation_coordinator
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    session = DictationSession(session_id="s", mode=mode, start_time=0.0)
    coordinator.current_state = DictationState.RECORDING
    coordinator.current_session = session
    coordinator.asr.transcript.commit([(0, "hello")])
    coordinator.asr.halt_streaming_capturer = lambda: [(0, "world")]
    coordinator.text_service.input_text = AsyncMock()

    asyncio.run(coordinator.stop_streaming_mode(session))

    coordinator.text_service.input_text.assert_awaited_once()
    assert coordinator.text_service.input_text.await_args.kwargs["text"] == "hello world"
    assert coordinator.current_state == DictationState.IDLE
