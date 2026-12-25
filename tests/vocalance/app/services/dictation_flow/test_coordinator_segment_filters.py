import pytest

from vocalance.app.services.dictation_flow.postprocess.coordinator_segment_filters import (
    is_isolated_stt_noise_fragment,
    is_likely_hallucination_fragment,
)


@pytest.mark.parametrize(
    "text,expected_noise",
    [
        ("", True),
        ("?", True),
        (".", True),
        ("ab", False),
        ("hello", False),
    ],
)
def test_is_isolated_stt_noise_fragment(text: str, expected_noise: bool) -> None:
    assert is_isolated_stt_noise_fragment(text) is expected_noise


@pytest.mark.parametrize(
    "text,expected",
    [
        ("a normal sentence that should pass through untouched", False),
        ("ab ab ab ab ab ab ab ab ab ab ab ab", True),
        ("x", False),
    ],
)
def test_is_likely_hallucination_fragment(text: str, expected: bool) -> None:
    assert is_likely_hallucination_fragment(text) is expected
