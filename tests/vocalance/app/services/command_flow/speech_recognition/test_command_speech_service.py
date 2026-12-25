import asyncio
from unittest.mock import AsyncMock

import pytest

from vocalance.app.events.core_events import (
    CommandAudioSegmentReadyEvent,
    CommandTextRecognizedEvent,
    RecognizedWord,
    UtteranceRecognizedEvent,
)
from vocalance.app.events.dictation_events import DictationModeDisableOthersEvent


@pytest.mark.asyncio
async def test_normal_mode_publishes_recognized_command_text(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize = AsyncMock(return_value="copy")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 1
    assert recognized[0].text == "copy"
    assert recognized[0].engine == "vosk"
    assert recognized[0].mode == "command"


@pytest.mark.asyncio
async def test_normal_mode_suppresses_blank_recognition(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize = AsyncMock(return_value="   ")
    recognized = event_collector(CommandTextRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000)
    )
    await asyncio.sleep(0.1)

    assert len(recognized) == 0


@pytest.mark.asyncio
async def test_dictation_utterance_yields_words_and_no_command(command_speech_service, command_audio_bytes, event_collector):
    spoken = [RecognizedWord(word="amber", start=0.1, end=0.5)]
    command_speech_service.vosk_engine.recognize_words = AsyncMock(return_value=spoken)
    recognized = event_collector(CommandTextRecognizedEvent)
    verdicts = event_collector(UtteranceRecognizedEvent)

    await command_speech_service.event_bus.publish(
        DictationModeDisableOthersEvent(dictation_mode_active=True, dictation_mode="hidden")
    )
    await asyncio.sleep(0.05)
    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=7)
    )
    await asyncio.sleep(0.1)

    assert recognized == []
    assert [(v.utterance_id, v.words) for v in verdicts] == [(7, spoken)]


@pytest.mark.asyncio
async def test_verdict_is_published_even_when_recognition_fails(command_speech_service, command_audio_bytes, event_collector):
    command_speech_service.vosk_engine.recognize = AsyncMock(side_effect=RuntimeError("boom"))
    verdicts = event_collector(UtteranceRecognizedEvent)

    await command_speech_service.event_bus.publish(
        CommandAudioSegmentReadyEvent(audio_bytes=command_audio_bytes, sample_rate=16000, utterance_id=3)
    )
    await asyncio.sleep(0.1)

    assert [(v.utterance_id, v.words) for v in verdicts] == [(3, [])]
