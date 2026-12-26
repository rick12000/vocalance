from unittest.mock import Mock, patch

import numpy as np

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import AudioSpan
from vocalance.app.services.dictation_flow.speech_recognition.parakeet_engine import (
    ParakeetEngine,
    normalize_audio_gain,
    resolve_parakeet_threads,
)


def test_resolve_parakeet_threads_explicit_and_auto():
    assert resolve_parakeet_threads(3) == 3
    auto = resolve_parakeet_threads(0)
    assert 2 <= auto <= 4


def test_normalize_audio_gain_boosts_quiet_speech_without_amplifying_silence():
    silence = np.zeros(1000, dtype=np.float32)
    assert np.all(normalize_audio_gain(silence) == 0.0)

    quiet = np.full(1000, 0.05, dtype=np.float32)
    boosted = normalize_audio_gain(quiet)
    assert float(np.max(np.abs(boosted))) == 0.25  # capped at 5x gain

    normal = np.full(1000, 0.8, dtype=np.float32)
    assert np.array_equal(normalize_audio_gain(normal), normal)


def test_parakeet_engine_loads_with_expected_cpu_options_and_warms_up():
    stream = Mock()
    stream.result = Mock(text="")
    recognizer = Mock()
    recognizer.create_stream.return_value = stream
    config = GlobalAppConfig()

    with patch("sherpa_onnx.OfflineRecognizer.from_transducer", return_value=recognizer) as mock_factory:
        engine = ParakeetEngine(config=config)

    kwargs = mock_factory.call_args.kwargs
    assert kwargs["provider"] == "cpu"
    assert kwargs["model_type"] == "nemo_transducer"
    assert kwargs["decoding_method"] == "greedy_search"
    assert kwargs["sample_rate"] == 16000
    assert recognizer.decode_stream.call_count == 1
    assert engine.recognizer is recognizer


def test_parakeet_engine_skips_ultra_short_audio(parakeet_engine_instance):
    tiny = np.zeros(800, dtype=np.float32)  # 0.05 s
    assert parakeet_engine_instance.transcribe_pcm(tiny, 16000) == ""


def test_parakeet_engine_splits_long_audio_at_pause_and_joins():
    sr = 16000
    texts = iter(["", "First sentence.", "Second sentence."])  # first is warm-up

    def make_stream():
        s = Mock()
        s.result = Mock(text=next(texts))
        return s

    recognizer = Mock()
    recognizer.create_stream.side_effect = make_stream
    config = GlobalAppConfig()

    with patch("sherpa_onnx.OfflineRecognizer.from_transducer", return_value=recognizer):
        engine = ParakeetEngine(config=config)

    # 35 s (> 30s default cap) with a 300 ms quiet pause at 28.0s - 28.3s.
    samples = np.ones(35 * sr, dtype=np.float32) * 0.4
    samples[int(28.0 * sr) : int(28.3 * sr)] = 0.0

    result = engine.transcribe_pcm(samples, sr)
    assert result == "First sentence. Second sentence."


def test_parakeet_engine_transcribe_spans_preserves_modifier_boundaries():
    texts = iter(["", "hello", "world"])  # first is warm-up
    recognizer = Mock()
    recognizer.create_stream.side_effect = lambda: Mock(result=Mock(text=next(texts)))

    with patch("sherpa_onnx.OfflineRecognizer.from_transducer", return_value=recognizer):
        engine = ParakeetEngine(config=GlobalAppConfig())

    spans = [
        AudioSpan(samples=np.ones(8000, dtype=np.float32) * 0.1, sample_rate=16000, modifiers=set()),
        AudioSpan(samples=np.ones(8000, dtype=np.float32) * 0.1, sample_rate=16000, modifiers={"upper"}),
    ]
    out = engine.transcribe_spans(spans)
    assert [(s.modifiers, txt) for s, txt in out] == [(set(), "hello"), ({"upper"}, "world")]


def test_parakeet_engine_returns_empty_when_recognizer_is_shut_down(parakeet_engine_instance):
    parakeet_engine_instance.recognizer = None
    audio = np.ones(8000, dtype=np.float32) * 0.2
    assert parakeet_engine_instance.transcribe_pcm(audio, 16000) == ""
