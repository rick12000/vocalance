import asyncio
from unittest.mock import AsyncMock, Mock

import pytest
from conftest import skip_if_headless

skip_if_headless()

from vocalance.app.events.core_events import RecognizedWord
from vocalance.app.events.dictation_events import FinalDictationTextEvent, PartialDictationTextEvent
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState


@pytest.fixture
def recording(dictation_coordinator):
    def start(mode: DictationMode):
        dictation_coordinator.alias_service.extract_aliases = lambda text: (text, {})
        dictation_coordinator.current_state = DictationState.RECORDING
        dictation_coordinator.current_session = DictationSession(session_id="s", mode=mode, start_time=0.0)
        dictation_coordinator.asr.asr_session = Mock(stop=Mock(return_value=[]))
        dictation_coordinator.text_service.input_text = AsyncMock()
        return dictation_coordinator

    return start


def dictate(coordinator, *steps) -> str:
    """Apply modifier toggles and committed text in order, then stop and return what was typed."""

    async def run() -> None:
        span = 0
        for step in steps:
            if isinstance(step, str):
                await coordinator.asr.on_transcript([(span, step)], [])
            else:
                await coordinator.toggle_modifier(step[0])
                span += 1
        await coordinator.stop_streaming_mode(coordinator.current_session)

    asyncio.run(run())
    return coordinator.text_service.input_text.await_args.kwargs["text"]


@pytest.mark.parametrize(
    "modifier,spoken,expected",
    [
        ("upper", ("big red", "door"), "Big Red Door"),
        ("capitals", ("big red", "door"), "BIG RED DOOR"),
        ("camel", ("get user", "name"), "GetUserName"),
        ("snake", ("get user", "name"), "get_user_name"),
        ("kebab", ("get user", "name"), "get-user-name"),
        ("diminish", ("Big Red", "Door"), "big red door"),
        ("strip", ("big, red", "door."), "big red door"),
        ("numeral", ("twenty", "three"), "23"),
    ],
)
def test_modifier_applies_only_between_its_start_and_end(recording, modifier, spoken, expected):
    coordinator = recording(DictationMode.HIDDEN)

    typed = dictate(coordinator, "Before, One.", (modifier,), *spoken, (modifier,), "After, Two.")

    assert typed == f"Before, One. {expected} After, Two."


@pytest.mark.parametrize(
    "steps,expected",
    [
        (("we are done.", ("spelling",), "question", "mark", ("spelling",), "Bye"), "we are done? Bye"),
        (("call", ("spelling",), "open paren", ("spelling",), "value"), "call (value"),
    ],
)
def test_spoken_symbols_join_the_surrounding_text(recording, steps, expected):
    assert dictate(recording(DictationMode.HIDDEN), *steps) == expected


def test_modified_interval_is_previewed_until_it_closes_then_published_once(recording):
    coordinator = recording(DictationMode.VISUAL)

    dictate(coordinator, "hello", ("camel",), "get user", "name", ("camel",), "bye")

    events = [call.args[0] for call in coordinator.event_bus.publish.await_args_list]
    assert [e.text for e in events if isinstance(e, FinalDictationTextEvent)] == ["hello", "GetUserName", "bye"]
    assert "GetUser" in [e.text for e in events if isinstance(e, PartialDictationTextEvent)]


def test_spoken_stop_word_stops_without_feeding_it_to_the_recognizer(recording):
    coordinator = recording(DictationMode.HIDDEN)
    session = coordinator.asr.asr_session
    for closed in (None, 1):
        coordinator.control_gate.feed_chunk(b"\x01\x00" * 480, 16000, closed is None, closed)

    asyncio.run(
        coordinator.apply_released_audio(coordinator.control_gate.resolve(1, [RecognizedWord(word="amber", start=0, end=0.5)]))
    )

    assert all(call.args[0] == b"" for call in session.add_audio_pcm16.call_args_list)
    assert coordinator.current_state == DictationState.IDLE
