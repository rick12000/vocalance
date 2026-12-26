import pytest

from vocalance.app.config.app_config import GlobalAppConfig
from vocalance.app.services.dictation_flow.speech_recognition.punctuation_engine import (
    PunctuationEngine,
    punctuation_assets_ready,
    strip_clause_punctuation,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        (
            "Can I ask? This would allow. A 5% rather than 20% VAT import tax,.",
            "can i ask this would allow a 5% rather than 20% vat import tax",
        ),
        ("haven't you checked CI/CD yet?", "haven't you checked ci/cd yet"),
        ("pre- or post-processing, or. heuristics!", "pre- or post-processing or heuristics"),
        ("", ""),
    ],
)
def test_strip_clause_punctuation_preserves_symbols_and_contractions(raw, expected):
    assert strip_clause_punctuation(raw) == expected


def test_default_punctuation_mode_is_text_model():
    cfg = GlobalAppConfig()
    assert cfg.stt.parakeet.punctuation_mode == "text_model"


def test_punctuation_engine_real_model_removes_pause_periods():
    cfg = GlobalAppConfig()
    if not punctuation_assets_ready(cfg):
        pytest.skip("Punctuation model not downloaded")
    engine = PunctuationEngine(cfg)
    raw = (
        "Can I ask if the item can be shipped under the Customs Code 9001102 such that it is classified "
        "as original artwork? This would allow. A 5% rather than 20% VAT import tax."
    )
    out = engine.punctuate(raw)
    assert "allow. A" not in out
    assert "5%" in out
    assert "20%" in out
    assert "9001102" in out
    assert out.startswith("Can I ask")
