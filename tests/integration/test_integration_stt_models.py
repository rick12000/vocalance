import time
from pathlib import Path

import numpy as np
import pytest


def get_expected_text(filename: str) -> str:
    """Extract expected text from filename."""
    name = filename.replace(".bytes", "").replace("_", " ")
    return name.lower().strip()


def load_audio_bytes(file_path: Path) -> bytes:
    """Load audio bytes from file."""
    with open(file_path, "rb") as audio_file:
        return audio_file.read()


def calculate_word_count(text: str) -> int:
    """Calculate number of words in text."""
    return len(text.strip().split())


def calculate_word_accuracy(expected: str, recognized: str) -> float:
    """Calculate per-word recall accuracy in ``[0.0, 1.0]``."""
    expected_words = expected.lower().strip().split()
    recognized_words = [word.lower().rstrip(".,!?;:") for word in recognized.strip().split()]

    total_words = len(expected_words)
    if total_words == 0:
        return 0.0

    correct_words = sum(1 for exp_word in expected_words if exp_word in recognized_words)
    return correct_words / total_words


def test_vosk_recognition_accuracy_and_performance(vosk_engine, vosk_test_files, sample_rate):
    single_word_results = []
    multi_word_results = []

    for file_path in vosk_test_files:
        expected_text = get_expected_text(file_path.name)
        word_count = calculate_word_count(expected_text)

        audio_bytes = load_audio_bytes(file_path)

        start_time = time.time()
        recognized_text = vosk_engine.recognize_sync(audio_bytes, sample_rate)
        runtime_ms = (time.time() - start_time) * 1000

        is_correct = recognized_text.strip().lower() == expected_text
        accuracy = 1.0 if is_correct else 0.0

        result = {
            "filename": file_path.name,
            "expected": expected_text,
            "recognized": recognized_text.strip().lower(),
            "correct": is_correct,
            "accuracy": accuracy,
            "runtime_ms": runtime_ms,
            "word_count": word_count,
        }

        if word_count == 1:
            single_word_results.append(result)
        else:
            multi_word_results.append(result)

    all_results = single_word_results + multi_word_results
    overall_accuracy = sum(item["accuracy"] for item in all_results) / len(all_results)
    overall_avg_runtime = sum(item["runtime_ms"] for item in all_results) / len(all_results)

    if single_word_results:
        single_word_accuracy = sum(item["accuracy"] for item in single_word_results) / len(single_word_results)
        single_word_avg_runtime = sum(item["runtime_ms"] for item in single_word_results) / len(single_word_results)
    else:
        single_word_accuracy = None
        single_word_avg_runtime = None

    if multi_word_results:
        multi_word_accuracy = sum(item["accuracy"] for item in multi_word_results) / len(multi_word_results)
        multi_word_avg_runtime = sum(item["runtime_ms"] for item in multi_word_results) / len(multi_word_results)
    else:
        multi_word_accuracy = None
        multi_word_avg_runtime = None

    assert overall_accuracy == 1.0
    assert overall_avg_runtime < 1000

    if single_word_results:
        assert single_word_accuracy == 1.0
        assert single_word_avg_runtime < 1000

    if multi_word_results:
        assert multi_word_accuracy == 1.0
        assert multi_word_avg_runtime < 1000


@pytest.mark.slow
@pytest.mark.integration
def test_parakeet_batch_dictation_accuracy(parakeet_engine, dictation_file, sample_rate):
    """Feed a short dictation file through ParakeetEngine and verify accuracy."""
    audio_bytes = load_audio_bytes(dictation_file)
    expected_text = "this is a test of the dictation capabilities"
    audio_float = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    start_time = time.time()
    full_text = parakeet_engine.transcribe_pcm(audio_float, sample_rate)
    runtime_s = time.time() - start_time

    accuracy = calculate_word_accuracy(expected_text, full_text.strip())

    assert runtime_s < 60.0
    assert accuracy >= 0.85
