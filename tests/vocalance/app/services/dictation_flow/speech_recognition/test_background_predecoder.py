import re
import threading
import time

import numpy as np

from vocalance.app.config.app_config import ASR_MODEL_ARTIFACT
from vocalance.app.services.dictation_flow.speech_recognition.audio_chunker import AudioSpan
from vocalance.app.services.dictation_flow.speech_recognition.background_predecoder import BackgroundChunkPredecoder


def test_asr_model_artifact_has_valid_sha256_for_every_file():
    assert ASR_MODEL_ARTIFACT.filenames
    for filename in ASR_MODEL_ARTIFACT.filenames:
        digest = ASR_MODEL_ARTIFACT.sha256.get(filename, "")
        assert re.fullmatch(r"[0-9a-f]{64}", digest.lower()), f"Missing or invalid SHA-256 for {filename}"


def test_background_predecoder_orders_results_and_frees_pcm():
    seen_calls: list[int] = []

    class FakeEngine:
        def transcribe_pcm(self, samples, sample_rate):
            idx = int(round(float(samples[0]) * 100.0))
            seen_calls.append(idx)
            time.sleep(0.02)
            return f"chunk {idx}"

    pre = BackgroundChunkPredecoder(lambda: FakeEngine())
    try:
        pre.start_session()
        for i in (1, 2, 3):
            arr = np.full(1600, i / 100.0, dtype=np.float32)
            assert pre.submit(AudioSpan(samples=arr, sample_rate=16000, group_id=0))

        results = pre.drain_results(timeout=5.0)
        assert [text for _span, text in results] == ["chunk 1", "chunk 2", "chunk 3"]
        assert seen_calls == [1, 2, 3]
        # PCM samples must be released after decoding to keep memory flat.
        assert all(span.samples.size == 0 for span, _text in results)
    finally:
        pre.shutdown(timeout=5.0)


def test_background_predecoder_discards_stale_session_and_handles_errors():
    started = threading.Event()
    release = threading.Event()

    class SlowOrFailingEngine:
        def __init__(self):
            self.calls = 0

        def transcribe_pcm(self, samples, sample_rate):
            self.calls += 1
            if self.calls == 1:
                started.set()
                release.wait(timeout=2.0)
                return "stale session text"
            if self.calls == 2:
                raise RuntimeError("boom")
            return "fresh text"

    engine = SlowOrFailingEngine()
    pre = BackgroundChunkPredecoder(lambda: engine)
    try:
        pre.start_session()
        pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000))
        assert started.wait(timeout=2.0)

        # Rotate session while first chunk is still in flight.
        pre.start_session()
        pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000))
        pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000))
        release.set()

        results = pre.drain_results(timeout=5.0)
        assert [text for _span, text in results] == ["fresh text"]
    finally:
        pre.shutdown(timeout=5.0)


def test_background_predecoder_shutdown_mid_decode_exits_cleanly():
    started = threading.Event()
    release = threading.Event()

    class BlockingEngine:
        def transcribe_pcm(self, samples, sample_rate):
            started.set()
            release.wait(timeout=2.0)
            return "never returned"

    pre = BackgroundChunkPredecoder(lambda: BlockingEngine())
    pre.start_session()
    pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000))
    pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000))
    assert started.wait(timeout=2.0)

    def releaser():
        time.sleep(0.05)
        release.set()

    threading.Thread(target=releaser, daemon=True).start()
    pre.shutdown(timeout=5.0)
    assert pre.submit(AudioSpan(samples=np.ones(100, dtype=np.float32), sample_rate=16000)) is False
