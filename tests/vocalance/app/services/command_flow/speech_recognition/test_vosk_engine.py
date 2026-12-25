import json
from unittest.mock import patch

import pytest


@pytest.mark.parametrize("recognized_text", ["hello world", "copy that", ""])
def test_recognize_sync_returns_final_result_text(vosk_engine_instance, mock_vosk_recognizer, recognized_text):
    mock_vosk_recognizer.FinalResult.return_value = json.dumps({"text": recognized_text})

    result = vosk_engine_instance.recognize_sync(b"\x00\x01" * 100, sample_rate=16000)

    assert result == recognized_text


def test_recognize_sync_defaults_to_empty_without_text_key(vosk_engine_instance, mock_vosk_recognizer):
    mock_vosk_recognizer.FinalResult.return_value = json.dumps({})

    result = vosk_engine_instance.recognize_sync(b"\x00\x01" * 100, sample_rate=16000)

    assert result == ""


def test_recognize_sync_skips_recognizer_on_empty_audio(vosk_engine_instance, mock_vosk_recognizer):
    result = vosk_engine_instance.recognize_sync(b"", sample_rate=16000)

    assert result == ""
    mock_vosk_recognizer.AcceptWaveform.assert_not_called()


def test_recognize_words_sync_returns_timed_words(vosk_engine_instance, mock_vosk_recognizer):
    mock_vosk_recognizer.AcceptWaveform.return_value = False
    mock_vosk_recognizer.FinalResult.return_value = json.dumps({"result": [{"word": "amber", "start": 0.1, "end": 0.5}]})

    with patch(
        "vocalance.app.services.command_flow.speech_recognition.vosk_engine.vosk.KaldiRecognizer",
        return_value=mock_vosk_recognizer,
    ):
        words = vosk_engine_instance.recognize_words_sync(b"\x00\x01" * 100)

    assert [(w.word, w.start, w.end) for w in words] == [("amber", 0.1, 0.5)]
