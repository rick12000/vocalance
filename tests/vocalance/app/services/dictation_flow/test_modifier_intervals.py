import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from conftest import skip_if_headless

skip_if_headless()

from vocalance.app.events.dictation_events import DictationControlEvent
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState


@pytest.fixture
def recording(dictation_coordinator):
    def start(mode: DictationMode):
        dictation_coordinator.alias_service.extract_aliases = lambda text: (text, {})
        dictation_coordinator.current_state = DictationState.RECORDING
        dictation_coordinator.current_session = DictationSession(session_id="s", mode=mode, start_time=0.0)
        dictation_coordinator.asr.buffer.reset()
        dictation_coordinator.text_service.input_text = AsyncMock()
        return dictation_coordinator

    return start


def dictate_spans(coordinator, *steps) -> str:
    """Record dummy audio spans separated by modifier toggles, map them to text, and stop."""

    texts: list[str] = []
    chunk = (np.ones(4000, dtype=np.int16) * 500).tobytes()

    async def run() -> None:
        for step in steps:
            if isinstance(step, str):
                coordinator.asr.feed_audio(chunk, 16000)
                texts.append(step)
            else:
                await coordinator.toggle_modifier(step[0])

        class FakeEngine:
            def transcribe_spans(self, spans):
                assert len(spans) == len(texts)
                return list(zip(spans, texts))

        coordinator.asr_engine = FakeEngine()
        await coordinator.stop_session()

    asyncio.run(run())
    return coordinator.text_service.input_text.await_args.kwargs["text"]


@pytest.mark.parametrize(
    "modifier,spoken,expected",
    [
        ("upper", "big red door", "Big Red Door"),
        ("capitals", "big red door", "BIG RED DOOR"),
        ("camel", "get user name", "GetUserName"),
        ("snake", "get user name", "get_user_name"),
        ("kebab", "get user name", "get-user-name"),
        ("diminish", "Big Red Door", "big red door"),
        ("strip", "big, red door.", "big red door"),
        ("numeral", "twenty three", "23"),
    ],
)
def test_modifier_applies_only_between_its_start_and_end(recording, modifier, spoken, expected):
    coordinator = recording(DictationMode.HIDDEN)

    typed = dictate_spans(coordinator, "Before, One.", (modifier,), spoken, (modifier,), "After, Two.")

    assert typed == f"Before, One. {expected} After, Two."


@pytest.mark.parametrize(
    "steps,expected",
    [
        (("we are done.", ("spelling",), "question mark", ("spelling",), "Bye"), "we are done? Bye"),
        (("call", ("spelling",), "open paren", ("spelling",), "value"), "call (value"),
    ],
)
def test_spoken_symbols_join_the_surrounding_text(recording, steps, expected):
    assert dictate_spans(recording(DictationMode.HIDDEN), *steps) == expected


def test_spoken_stop_word_gracefully_transcribes_and_stops(recording):
    coordinator = recording(DictationMode.HIDDEN)
    coordinator.asr.transcribe_spans = AsyncMock(return_value="done")

    async def run():
        spawned: list[asyncio.Task] = []
        coordinator.lifecycle.spawn = lambda coro, *, name=None: (spawned.append(t := asyncio.create_task(coro, name=name)) or t)
        await coordinator.handle_dictation_control(DictationControlEvent(action="stop", phrase="amber"))
        await asyncio.gather(*spawned)

    asyncio.run(run())

    coordinator.asr.transcribe_spans.assert_awaited_once()
    assert coordinator.current_state == DictationState.IDLE
