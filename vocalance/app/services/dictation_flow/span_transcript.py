from __future__ import annotations

from typing import Callable, Sequence

from pydantic import BaseModel, Field

from vocalance.app.events.dictation_events import DictationModifierId
from vocalance.app.services.dictation_flow.postprocess.coordinator_segment_filters import is_likely_hallucination_fragment

OPENING_SYMBOLS = "([{<#@$€£"
SENTENCE_PUNCTUATION = ".,;:!?"


class Span(BaseModel):
    modifiers: set[DictationModifierId] = Field(default_factory=set)
    explicit_modifiers: set[DictationModifierId] = Field(default_factory=set)
    pieces: list[str] = Field(default_factory=list)

    @property
    def raw_text(self) -> str:
        return " ".join(self.pieces)


SpanFormatter = Callable[[str, Span, str], str]


def join_span(preceding: str, text: str, span: Span) -> str:
    if not preceding:
        return text.lstrip()
    if not text:
        return preceding
    if "spelling" in span.modifiers:
        if text[0] in SENTENCE_PUNCTUATION and preceding[-1] in SENTENCE_PUNCTUATION:
            preceding = preceding[:-1]
        return preceding + text
    if preceding[-1] in OPENING_SYMBOLS:
        return preceding + text
    return f"{preceding} {text}"


def render_spans(spans: Sequence[Span], format_span: SpanFormatter) -> str:
    """Format and join completed modifier spans in spoken order."""
    rendered = ""
    for span in spans:
        raw = span.raw_text
        if not raw or is_likely_hallucination_fragment(raw, rendered):
            continue
        formatted = format_span(raw, span, rendered)
        if formatted:
            rendered = join_span(rendered, formatted, span)
    return rendered
