import asyncio
from unittest.mock import Mock

import pytest

from vocalance.app.config.command_types import PauseCommand, ResumeCommand
from vocalance.app.events.command_events import SystemControlCommandParsedEvent
from vocalance.app.events.core_events import (
    CommandAudioSegmentReadyEvent,
    CommandTextRecognizedEvent,
    SegmentedAudioChunkEvent,
)
from vocalance.app.events.dictation_events import (
    DictationControlEvent,
    DictationModeDisableOthersEvent,
    DictationPausedStateEvent,
)
from vocalance.app.events.grid_events import GridStateEvent
from vocalance.app.services.command_flow.speech_recognition.command_speech_service import GRID_HOMOPHONE_WORDS
from vocalance.app.services.command_flow.speech_recognition.vosk_engine import extract_min_word_confidence


@pytest.mark.asyncio
async def test_normal_mode_publishes_recognized_command_text(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("copy", 0.95))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=1)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 1
    assert recognized[0].text == "copy"
    assert recognized[0].engine == "vosk"
    assert recognized[0].mode == "command"


@pytest.mark.asyncio
async def test_low_confidence_command_is_dropped(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("amend", 0.25))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=3)
    )
    await asyncio.sleep(0.1)

    assert recognized == []


@pytest.mark.asyncio
async def test_fast_highway_dispatches_immediately_and_skips_duplicate_segment_ready(
    command_speech_service, command_audio_bytes, event_collector
):
    command_speech_service.spotter_rec.PartialResult = Mock(return_value='{"partial": "right click"}')
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("right click", 1.0))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x00\x00" * 480, sample_rate=16000, in_utterance=False, closed_utterance_id=42)
    )
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=42)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 1
    assert recognized[0].text == "right click"
    assert recognized[0].engine == "vosk-highway"


@pytest.mark.asyncio
async def test_normal_mode_suppresses_blank_and_unk(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("[unk]", 0.0))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=2)
    )
    await asyncio.sleep(0.1)

    assert recognized == []


@pytest.mark.asyncio
async def test_dictation_mode_emits_parallel_control_event_and_no_command(
    command_speech_service, command_audio_bytes, event_collector
):
    command_speech_service.vosk_engine.recognize_sync = Mock(return_value="amber")
    recognized = event_collector(CommandTextRecognizedEvent)
    controls = event_collector(DictationControlEvent)

    await command_speech_service.event_bus.publish(
        DictationModeDisableOthersEvent(dictation_mode_active=True, dictation_mode="hidden")
    )
    await asyncio.sleep(0.05)
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=7)
    )
    await asyncio.sleep(0.1)

    assert recognized == []
    assert [(control.action, control.phrase) for control in controls] == [("stop", "amber")]


@pytest.mark.asyncio
async def test_system_paused_ignores_non_resume_commands(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("copy", 1.0))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=PauseCommand()))
    await asyncio.sleep(0.05)
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=8)
    )
    await asyncio.sleep(0.05)
    assert recognized == []

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("resume", 1.0))
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=9)
    )
    await asyncio.sleep(0.05)
    assert [event.text for event in recognized] == ["resume"]

    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=ResumeCommand()))


@pytest.mark.asyncio
async def test_duplicate_stuttered_word_is_collapsed(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("click click", 1.0))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=12)
    )
    await asyncio.sleep(0.1)

    assert [event.text for event in recognized] == ["click"]


@pytest.mark.asyncio
async def test_fast_highway_vetoes_when_full_lm_disagrees_or_low_confidence(command_speech_service, event_collector):
    recognized = event_collector(CommandTextRecognizedEvent)

    # Disagreement: spotter proposes "right click" but full LM hears "click".
    command_speech_service.spotter_rec.PartialResult = Mock(return_value='{"partial": "right click"}')
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("click", 0.95))
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.05)
    assert recognized == []

    # Same vetoed candidate must not trigger another full-LM decode on the next chunk.
    assert command_speech_service.vosk_engine.recognize_open_with_confidence_sync.call_count == 1
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.05)
    assert command_speech_service.vosk_engine.recognize_open_with_confidence_sync.call_count == 1

    # Low confidence: full LM agrees on text but confidence is below threshold.
    command_speech_service.spotter_rec.PartialResult = Mock(return_value='{"partial": "copy"}')
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("copy", 0.40))
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.05)
    assert recognized == []


@pytest.mark.asyncio
async def test_grid_highway_fires_with_high_confidence_and_drops_low_confidence(command_speech_service, event_collector):
    await command_speech_service.event_bus.publish(GridStateEvent(state="visible", config={"num_rects": 4000}))
    await asyncio.sleep(0.05)

    recognized = event_collector(CommandTextRecognizedEvent)

    # Low-confidence full-LM verification must NOT fire.
    command_speech_service.spotter_rec.PartialResult = Mock(return_value='{"partial": "five one two"}')
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("five one two", 0.40))
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.05)
    assert recognized == []

    # Utterance closes and resets veto state; next utterance verifies and fires immediately.
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x00\x00" * 480, sample_rate=16000, in_utterance=False, closed_utterance_id=19)
    )
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("five one two", 0.98))
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.1)
    assert [event.text for event in recognized] == ["five one two"]
    assert recognized[0].engine == "vosk-grid-fast"


@pytest.mark.asyncio
async def test_grid_mode_uses_full_english_lm_and_rejects_out_of_range(
    command_speech_service, command_audio_bytes, event_collector
):
    await command_speech_service.event_bus.publish(GridStateEvent(state="visible", config={"num_rects": 1000}))
    await asyncio.sleep(0.05)

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("eight hundred ninety", 0.95))
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=55)
    )
    await asyncio.sleep(0.1)

    assert [event.text for event in recognized] == ["eight hundred ninety"]
    assert recognized[0].engine == "vosk-grid"

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("eighty one hundred ninety", 0.95))
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=56)
    )
    await asyncio.sleep(0.1)
    assert len(recognized) == 1


def test_extract_min_word_confidence_rescales_grid_homophones_per_word():
    # Grid homophone split ('for' vs 'four') clears threshold in either direction.
    assert (
        extract_min_word_confidence(entries=[{"word": "for", "conf": 0.53}], text="for", homophone_words=GRID_HOMOPHONE_WORDS)
        == 1.0
    )
    assert extract_min_word_confidence(
        entries=[{"word": "four", "conf": 0.40}], text="four", homophone_words=GRID_HOMOPHONE_WORDS
    ) == pytest.approx(0.80)
    # Noise blip even on a homophone stays rejected (< 0.50).
    assert extract_min_word_confidence(
        entries=[{"word": "for", "conf": 0.15}], text="for", homophone_words=GRID_HOMOPHONE_WORDS
    ) == pytest.approx(0.30)
    # Mixed utterance still fails on the low-confidence non-homophone word.
    mixed = [{"word": "for", "conf": 0.53}, {"word": "nine", "conf": 0.35}]
    assert extract_min_word_confidence(entries=mixed, text="for nine", homophone_words=GRID_HOMOPHONE_WORDS) == pytest.approx(0.35)
    # When homophone_words is None, no rescaling occurs.
    assert extract_min_word_confidence(entries=[{"word": "for", "conf": 0.53}], text="for", homophone_words=None) == pytest.approx(
        0.53
    )


@pytest.mark.asyncio
async def test_normal_mode_passes_numeric_homophones_for_confidence_rescaling(
    command_speech_service, command_audio_bytes, event_collector
):
    captured_kwargs = {}

    def fake_recognize(*, audio_bytes, homophone_words=None):
        captured_kwargs["homophone_words"] = homophone_words
        return "scroll down for", 0.70

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(side_effect=fake_recognize)
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=77)
    )
    await asyncio.sleep(0.1)

    assert [event.text for event in recognized] == ["scroll down for"]
    assert captured_kwargs["homophone_words"] == GRID_HOMOPHONE_WORDS
    assert {"to", "too", "two", "for", "fore", "four", "ate", "eight", "won", "one", "free", "three"}.issubset(
        captured_kwargs["homophone_words"]
    )


@pytest.mark.asyncio
async def test_paused_mode_disables_numeric_homophone_rescaling(command_speech_service, command_audio_bytes):
    captured_kwargs = {}

    def fake_recognize(*, audio_bytes, homophone_words=None):
        captured_kwargs["homophone_words"] = homophone_words
        return "copy", 0.90

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(side_effect=fake_recognize)

    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=PauseCommand()))
    await asyncio.sleep(0.05)
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=78)
    )
    await asyncio.sleep(0.1)

    assert captured_kwargs["homophone_words"] is None
    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=ResumeCommand()))


@pytest.mark.asyncio
async def test_dictation_paused_routes_low_confidence_pause_word_and_bypasses_grid(
    command_speech_service, command_audio_bytes, event_collector
):
    controls = event_collector(DictationControlEvent)
    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("yellow", 0.20))

    await command_speech_service.event_bus.publish(DictationPausedStateEvent(is_paused=True, mode="hidden"))
    await command_speech_service.event_bus.publish(GridStateEvent(state="visible", config={"num_rects": 100}))
    await asyncio.sleep(0.05)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=80)
    )
    await asyncio.sleep(0.1)

    assert len(controls) == 1
    assert controls[0].action == "pause"
    assert controls[0].phrase == "yellow"
    assert controls[0].start_ts is None
    assert controls[0].end_ts is None

    command_speech_service.vosk_engine.recognize_open_with_confidence_sync = Mock(return_value=("amber", 0.20))
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=81)
    )
    await asyncio.sleep(0.1)

    assert len(controls) == 2
    assert controls[1].action == "stop"
    assert controls[1].phrase == "amber"
