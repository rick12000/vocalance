import numpy as np
import pytest

from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import (
    SessionAudioBuffer,
    find_quietest_energy_window,
    join_transcript_segments,
    split_at_pauses,
)


def test_split_at_pauses_returns_single_chunk_within_cap_plus_tail_allowance():
    sr = 16000
    samples = np.ones(int(30.4 * sr), dtype=np.float32) * 0.2
    chunks = split_at_pauses(samples, sr, max_segment_seconds=30.0, tail_allowance_seconds=0.5)
    assert len(chunks) == 1
    assert chunks[0].size == samples.size


def test_split_at_pauses_cuts_inside_quiet_pause_not_mid_word():
    sr = 16000
    # 35 s loud speech with a 300 ms quiet pause at 28.0s - 28.3s.
    samples = np.ones(35 * sr, dtype=np.float32) * 0.5
    pause_start = int(28.0 * sr)
    pause_end = int(28.3 * sr)
    samples[pause_start:pause_end] = 0.0

    chunks = split_at_pauses(samples, sr, max_segment_seconds=30.0, search_seconds=4.0, pause_window_ms=100)
    assert len(chunks) == 2
    assert pause_start <= chunks[0].size <= pause_end
    assert chunks[0].size + chunks[1].size == samples.size


def test_split_at_pauses_falls_back_to_limit_when_no_quiet_window():
    sr = 16000
    samples = np.ones(40 * sr, dtype=np.float32) * 0.4
    chunks = split_at_pauses(samples, sr, max_segment_seconds=30.0, search_seconds=4.0)
    assert len(chunks) == 2
    assert chunks[0].size == 30 * sr


def test_find_quietest_energy_window_picks_middle_of_silence_run():
    energies = np.array([10.0, 10.0, 0.0, 0.0, 0.0, 0.0, 10.0], dtype=np.float64)
    found = find_quietest_energy_window(energies, window_frames=2)
    assert found is not None
    quietest, boundary, mid = found
    assert quietest == 0.0
    assert boundary == 10.0
    assert mid == 4


def test_join_transcript_segments_handles_english_and_cjk():
    assert join_transcript_segments(["Hello world.", "Next sentence."]) == "Hello world. Next sentence."
    assert join_transcript_segments(["你好", "世界"]) == "你好世界"
    assert join_transcript_segments(["  ", "Only one", ""]) == "Only one"


def test_session_audio_buffer_slices_exact_modifier_spans():
    buf = SessionAudioBuffer(sample_rate=16000)
    buf.reset(initial_modifiers=set())
    buf.append_pcm16((np.ones(1600, dtype=np.int16) * 1000).tobytes(), 16000)
    buf.start_span({"upper"}, {"upper"})
    buf.append_pcm16((np.ones(3200, dtype=np.int16) * 2000).tobytes(), 16000)
    buf.start_span(set(), set())
    buf.append_pcm16((np.ones(800, dtype=np.int16) * 3000).tobytes(), 16000)

    spans = buf.drain_spans()
    assert [s.samples.size for s in spans] == [1600, 3200, 800]
    assert spans[0].modifiers == set()
    assert spans[1].modifiers == {"upper"}
    assert spans[2].modifiers == set()
    assert buf.total_samples() == 0
    assert spans[0].samples.dtype == np.float32


def test_session_audio_buffer_resamples_mismatched_rate():
    buf = SessionAudioBuffer(sample_rate=16000)
    buf.append_pcm16(np.zeros(4800, dtype=np.int16).tobytes(), 48000)
    assert buf.total_samples() == pytest.approx(1600, abs=1)
