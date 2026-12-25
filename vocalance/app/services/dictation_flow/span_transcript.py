from __future__ import annotations

from typing import Callable, Optional

from pydantic import BaseModel, Field

from vocalance.app.events.dictation_events import DictationModifierId
from vocalance.app.services.dictation_flow.postprocess.coordinator_segment_filters import is_likely_hallucination_fragment
from vocalance.app.services.dictation_flow.speech_recognition.xasr_engine import SpanText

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


class SpanTranscript:
    def __init__(self, format_span: SpanFormatter) -> None:
        self.format_span = format_span
        self.reset(modifiers=set())

    def reset(self, modifiers: set[DictationModifierId]) -> None:
        self.spans: list[Span] = [Span(modifiers=modifiers)]
        self.closed_spans = 0

    def start_span(self, modifiers: set[DictationModifierId], explicit_modifiers: set[DictationModifierId]) -> None:
        self.spans.append(Span(modifiers=modifiers, explicit_modifiers=explicit_modifiers))

    def commit(self, committed: SpanText) -> list[str]:
        finished: list[str] = []
        for index, text in committed:
            if is_likely_hallucination_fragment(text):
                continue
            finished.extend(self.close_spans(end=index))
            span = self.spans[index]
            span.pieces.append(text)
            if not span.modifiers:
                finished.append(self.format_span(text, span, "").strip())
        return [text for text in finished if text]

    def close_spans(self, end: int) -> list[str]:
        finished: list[str] = []
        for index in range(self.closed_spans, end):
            span = self.spans[index]
            if span.modifiers and span.pieces:
                finished.append(self.format_span(span.raw_text, span, self.render(end=index)).strip())
        self.closed_spans = max(self.closed_spans, end)
        return [text for text in finished if text]

    def preview(self, provisional: SpanText) -> str:
        pending = dict(provisional)
        parts: list[str] = []
        for index in range(self.closed_spans, len(self.spans)):
            span = self.spans[index]
            committed = span.raw_text if span.modifiers else ""
            raw_text = f"{committed} {pending.get(index, '')}".strip()
            if raw_text and not is_likely_hallucination_fragment(raw_text):
                parts.append(self.format_span(raw_text, span, self.render(end=index)).strip())
        return " ".join(part for part in parts if part)

    def render(self, end: Optional[int]) -> str:
        rendered = ""
        for span in self.spans[:end]:
            if span.pieces:
                rendered = join_span(rendered, self.format_span(span.raw_text, span, rendered), span)
        return rendered
