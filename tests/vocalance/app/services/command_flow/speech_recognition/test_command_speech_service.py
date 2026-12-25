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
from vocalance.app.events.dictation_events import DictationControlEvent, DictationModeDisableOthersEvent


@pytest.mark.asyncio
async def test_normal_mode_publishes_recognized_command_text(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="copy")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=1)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 1
    assert recognized[0].text == "copy"
    assert recognized[0].engine == "vosk-grammar"
    assert recognized[0].mode == "command"


@pytest.mark.asyncio
async def test_fast_highway_dispatches_immediately_and_skips_duplicate_segment_ready(
    command_speech_service, command_audio_bytes, event_collector
):
    command_speech_service._cmd_rec.PartialResult = Mock(return_value='{"partial": "right click"}')
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="right click")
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
async def test_mark_unk_falls_back_to_open_recognizer(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="mark [unk]")
    command_speech_service.vosk_engine.recognize_sync = Mock(return_value="mark terminal")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=5)
    )
    await asyncio.sleep(0.1)

    assert [e.text for e in recognized] == ["mark terminal"]


@pytest.mark.asyncio
async def test_normal_mode_suppresses_blank_and_unk(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="[unk]")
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
    assert [(c.action, c.phrase) for c in controls] == [("stop", "amber")]


@pytest.mark.asyncio
async def test_system_paused_ignores_non_resume_commands(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="copy")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=PauseCommand()))
    await asyncio.sleep(0.05)
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=8)
    )
    await asyncio.sleep(0.05)
    assert recognized == []

    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="resume")
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=9)
    )
    await asyncio.sleep(0.05)
    assert [e.text for e in recognized] == ["resume"]

    await command_speech_service.event_bus.publish(SystemControlCommandParsedEvent(command=ResumeCommand()))


@pytest.mark.asyncio
async def test_duplicate_stuttered_word_is_collapsed(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize_with_recognizer_sync = Mock(return_value="click click")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=12)
    )
    await asyncio.sleep(0.1)

    assert [e.text for e in recognized] == ["click"]


@pytest.mark.asyncio
async def test_grid_final_digit_fires_immediately_when_no_extension_fits(command_speech_service, event_collector):
    from vocalance.app.events.grid_events import GridStateEvent

    await command_speech_service.event_bus.publish(GridStateEvent(state="visible", config={"num_rects": 500}))
    await asyncio.sleep(0.05)

    command_speech_service._cmd_rec.PartialResult = Mock(return_value='{"partial": "four one three"}')
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await command_speech_service.event_bus.publish(
        SegmentedAudioChunkEvent(pcm_bytes=b"\x01\x00" * 480, sample_rate=16000, in_utterance=True, closed_utterance_id=None)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 1
    assert recognized[0].text == "four one three"
    assert recognized[0].engine == "vosk-grid-fast"


@pytest.mark.asyncio
async def test_grid_mode_uses_full_english_lm_and_rejects_out_of_range(
    command_speech_service, command_audio_bytes, event_collector
):
    from vocalance.app.events.grid_events import GridStateEvent

    await command_speech_service.event_bus.publish(GridStateEvent(state="visible", config={"num_rects": 1000}))
    await asyncio.sleep(0.05)

    command_speech_service.vosk_engine.recognize_sync = Mock(return_value="eight hundred ninety")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=55)
    )
    await asyncio.sleep(0.1)

    assert [e.text for e in recognized] == ["eight hundred ninety"]
    assert recognized[0].engine == "vosk-grid"

    # Out-of-range or garbage phrase is ignored safely instead of misclicking.
    command_speech_service.vosk_engine.recognize_sync = Mock(return_value="eighty one hundred ninety")
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=56)
    )
    await asyncio.sleep(0.1)
    assert len(recognized) == 1
