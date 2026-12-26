import asyncio
from unittest.mock import AsyncMock

import numpy as np
import pytest
from conftest import skip_if_headless

skip_if_headless()

from vocalance.app.events.core_events import AudioChunkCapturedEvent
from vocalance.app.events.dictation_events import DictationControlEvent, DictationSessionEvent
from vocalance.app.services.dictation_flow.dictation_coordinator import (
    DictationSegmentPipeline,
    TypeSilenceTracker,
    substitute_alias_placeholders,
)
from vocalance.app.services.dictation_flow.span_transcript import Span
from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import AudioSpan
from vocalance.app.services.dictation_flow.types import DictationMode, DictationSession, DictationState


@pytest.mark.parametrize(
    "from_state,to_state",
    [
        (DictationState.IDLE, DictationState.PROCESSING_LLM),
        (DictationState.IDLE, DictationState.TRANSCRIBING),
        (DictationState.PROCESSING_LLM, DictationState.RECORDING),
        (DictationState.TRANSCRIBING, DictationState.RECORDING),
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
        (DictationState.RECORDING, DictationState.PAUSED),
        (DictationState.RECORDING, DictationState.TRANSCRIBING),
        (DictationState.PAUSED, DictationState.TRANSCRIBING),
        (DictationState.TRANSCRIBING, DictationState.PROCESSING_LLM),
        (DictationState.TRANSCRIBING, DictationState.IDLE),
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


@pytest.mark.parametrize("mode", [DictationMode.TYPE, DictationMode.HIDDEN])
def test_stop_batch_transcribes_and_pastes_once(dictation_coordinator, mode):
    coordinator = dictation_coordinator
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    coordinator.hotword_service.hotwords = ["PostgreSQL"]
    session = DictationSession(session_id="s", mode=mode, start_time=0.0)
    coordinator.current_state = DictationState.TRANSCRIBING
    coordinator.current_session = session
    coordinator.asr.buffer.reset()
    coordinator.asr.buffer.append_pcm16(np.zeros(16000, dtype=np.int16).tobytes(), 16000)
    coordinator.asr.transcribe_spans = AsyncMock(return_value="using postgresql today")
    coordinator.text_service.input_text = AsyncMock()

    asyncio.run(coordinator.finalize_recording_session(session))

    coordinator.text_service.input_text.assert_awaited_once()
    assert coordinator.text_service.input_text.await_args.kwargs["text"] == "using PostgreSQL today"
    assert coordinator.current_state == DictationState.IDLE
    events = [call.args[0] for call in coordinator.event_bus.publish.await_args_list]
    assert any(isinstance(e, DictationSessionEvent) and e.state == "transcribing" for e in events)


def test_smart_mode_passes_hotwords_into_llm_session(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    coordinator.hotword_service.hotwords = ["FastAPI", "React Server Components"]
    session = DictationSession(session_id="s", mode=DictationMode.SMART, start_time=0.0)
    coordinator.current_state = DictationState.TRANSCRIBING
    coordinator.current_session = session
    coordinator.asr.buffer.reset()
    coordinator.asr.buffer.append_pcm16(np.zeros(16000, dtype=np.int16).tobytes(), 16000)
    coordinator.asr.transcribe_spans = AsyncMock(return_value="testing fastapi")

    asyncio.run(coordinator.finalize_recording_session(session))

    assert coordinator.current_state == DictationState.PROCESSING_LLM
    assert coordinator.pending_llm_session is not None
    assert coordinator.pending_llm_session.raw_text == "testing FastAPI"
    assert coordinator.pending_llm_session.hotwords == ("FastAPI", "React Server Components")


def test_type_silence_tracker_detects_speech_then_silence():
    tracker = TypeSilenceTracker(sample_rate=16000)
    quiet = np.zeros(480, dtype=np.int16).tobytes()
    t = np.arange(480, dtype=np.float32) / 16000.0
    loud = (np.sin(2.0 * np.pi * 440.0 * t) * 12000.0).astype(np.int16).tobytes()

    for i in range(25):
        tracker.feed_pcm16(quiet, now=float(i) * 0.03)
    assert tracker.trailing_silence_seconds(now=1.0) is None

    tracker.feed_pcm16(loud, now=2.0)
    assert tracker.trailing_silence_seconds(now=2.0) == pytest.approx(0.0)
    tracker.feed_pcm16(quiet, now=3.5)
    assert tracker.trailing_silence_seconds(now=3.5) == pytest.approx(1.5)


def test_pause_does_not_inject_synthetic_silence(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.current_state = DictationState.RECORDING
    coordinator.current_session = DictationSession(session_id="s", mode=DictationMode.HIDDEN, start_time=0.0)
    coordinator.asr.buffer.reset()
    chunk = np.ones(1600, dtype=np.int16).tobytes()

    coordinator.asr.feed_audio(chunk, 16000)
    asyncio.run(coordinator.pause_session())
    # Audio arriving while paused must be ignored cleanly.
    coordinator.handle_audio_chunk(AudioChunkCapturedEvent(pcm_bytes=chunk, timestamp=1.0, sample_rate=16000))
    spans: list[AudioSpan] = coordinator.asr.drain_spans()
    assert len(spans) == 1
    assert spans[0].samples.size == 1600


def test_stop_control_event_excises_stop_word_audio(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.current_state = DictationState.RECORDING
    coordinator.current_session = DictationSession(session_id="s", mode=DictationMode.HIDDEN, start_time=0.0)
    coordinator.asr.buffer.reset()
    # 1.0s speech (t=10.0..11.0) followed by 0.4s "amber" (t=11.0..11.4)
    coordinator.handle_audio_chunk(
        AudioChunkCapturedEvent(pcm_bytes=np.full(16000, 1000, dtype=np.int16).tobytes(), timestamp=11.0, sample_rate=16000)
    )
    coordinator.handle_audio_chunk(
        AudioChunkCapturedEvent(pcm_bytes=np.full(6400, 9000, dtype=np.int16).tobytes(), timestamp=11.4, sample_rate=16000)
    )

    seen_spans: list[AudioSpan] = []

    class CapturingEngine:
        def transcribe_spans(self, spans):
            seen_spans.extend(spans)
            return [(s, "hello") for s in spans]

    coordinator.asr_engine = CapturingEngine()
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    coordinator.text_service.input_text = AsyncMock()

    asyncio.run(
        coordinator.handle_dictation_control(DictationControlEvent(action="stop", phrase="amber", start_ts=11.0, end_ts=11.4))
    )

    assert len(seen_spans) == 1
    assert seen_spans[0].samples.size == 16000
    assert coordinator.text_service.input_text.await_args.kwargs["text"] == "hello"


def test_modifier_control_event_excises_modifier_audio_and_splits_span(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.current_state = DictationState.RECORDING
    coordinator.current_session = DictationSession(session_id="s", mode=DictationMode.HIDDEN, start_time=0.0)
    coordinator.asr.buffer.reset()
    coordinator.handle_audio_chunk(
        AudioChunkCapturedEvent(pcm_bytes=np.full(16000, 1000, dtype=np.int16).tobytes(), timestamp=1.0, sample_rate=16000)
    )
    coordinator.handle_audio_chunk(
        AudioChunkCapturedEvent(pcm_bytes=np.full(6400, 9000, dtype=np.int16).tobytes(), timestamp=1.4, sample_rate=16000)
    )
    coordinator.handle_audio_chunk(
        AudioChunkCapturedEvent(pcm_bytes=np.full(8000, 2000, dtype=np.int16).tobytes(), timestamp=1.9, sample_rate=16000)
    )

    asyncio.run(
        coordinator.handle_dictation_control(DictationControlEvent(action="upper", phrase="upper", start_ts=1.0, end_ts=1.4))
    )

    spans = coordinator.asr.drain_spans()
    assert [s.samples.size for s in spans] == [16000, 8000]
    assert spans[0].modifiers == set()
    assert spans[1].modifiers == {"upper"}


def test_text_model_punctuation_runs_before_hotwords_and_skips_type_mode(dictation_coordinator):
    coordinator = dictation_coordinator
    coordinator.alias_service.extract_aliases = lambda text: (text, {})
    coordinator.hotword_service.hotwords = ["VAT", "PostgreSQL"]
    coordinator.config.stt.parakeet.punctuation_mode = "text_model"
    fake_punct = type("FakePunct", (), {"punctuate": lambda _self, t: "this uses vat and postgresql."})()
    coordinator.punctuation_engine = fake_punct
    coordinator.text_service.input_text = AsyncMock()

    hidden_session = DictationSession(session_id="h", mode=DictationMode.HIDDEN, start_time=0.0)
    coordinator.current_state = DictationState.TRANSCRIBING
    coordinator.current_session = hidden_session
    coordinator.asr.transcribe_spans = AsyncMock(return_value="this uses. vat and postgresql")
    asyncio.run(coordinator.finalize_recording_session(hidden_session))
    assert coordinator.text_service.input_text.await_args.kwargs["text"] == "this uses VAT and PostgreSQL."

    # TYPE mode carries {"strip", "diminish"} so text_model punctuation must be skipped.
    coordinator.text_service.input_text.reset_mock()
    called = False

    def spy(_self, _t):
        nonlocal called
        called = True
        return "SHOULD NOT RUN."

    coordinator.punctuation_engine = type("SpyPunct", (), {"punctuate": spy})()
    type_session = DictationSession(
        session_id="t", mode=DictationMode.TYPE, start_time=0.0, active_modifiers={"strip", "diminish"}
    )
    coordinator.current_state = DictationState.TRANSCRIBING
    coordinator.current_session = type_session
    coordinator.asr.transcribe_spans = AsyncMock(return_value="hello world")
    asyncio.run(coordinator.finalize_recording_session(type_session))
    assert called is False
    assert coordinator.text_service.input_text.await_args.kwargs["text"] == "hello world"
