from __future__ import annotations

import re
from typing import Iterable, get_args

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.events.dictation_events import DictationModifierId

MIN_FRAGMENT_LENGTH = 2
PUNCT_CHARS = ".,;:!?"
EMPTY_TERMINAL_TRIGGERS: tuple[str, ...] = ()


def active_dictation_control_phrases(config: DictationConfig) -> tuple[str, ...]:
    """Return active control phrases while dictating (stop, pause, and modifiers; never start words)."""
    raw_phrases = [config.stop_trigger, config.pause_trigger]
    for modifier in get_args(DictationModifierId):
        raw_phrases.append(getattr(config, f"modifier_{modifier}_phrase"))

    seen: set[str] = set()
    normalized: list[str] = []
    for raw_phrase in raw_phrases:
        phrase = " ".join(raw_phrase.lower().split())
        if phrase and phrase not in seen:
            seen.add(phrase)
            normalized.append(phrase)
    normalized.sort(key=len, reverse=True)
    return tuple(normalized)


def strip_single_phrase(text: str, phrase: str, *, always_strip_trailing_punct: bool) -> str:
    """Remove occurrences of ``phrase`` without leaving orphaned punctuation glued onto prior punctuation."""
    pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)([.,;:!?]*)", re.IGNORECASE)

    def replace(match: re.Match[str]) -> str:
        trailing_punct = match.group(1)
        if not trailing_punct or always_strip_trailing_punct:
            return ""
        # Keep trailing punctuation only when the preceding non-space character is NOT already punctuation
        # (so "hello world upper." -> "hello world.", while "yes. upper." -> "yes.").
        before = text[: match.start()].rstrip()
        if before and before[-1] in PUNCT_CHARS:
            return ""
        return trailing_punct

    return pattern.sub(replace, text)


def strip_control_words(
    text: str,
    control_phrases: Iterable[str],
    terminal_triggers: Iterable[str] = EMPTY_TERMINAL_TRIGGERS,
    *,
    strip_trailing_fragments: bool = False,
) -> str:
    """Fallback cleanup for spoken control words and trailing partial trigger fragments.

    Primary removal happens at the audio layer via timestamped excision before ASR;
    this pass handles rare misses without leaving orphaned punctuation like ``?.``,
    ``.?,`` or ``,.`` behind.
    """
    if not text:
        return text

    terminal_set = {" ".join(trigger.lower().split()) for trigger in terminal_triggers if trigger and trigger.strip()}
    phrases = sorted(
        {" ".join(phrase.lower().split()) for phrase in control_phrases if phrase and phrase.strip()},
        key=len,
        reverse=True,
    )

    output = text
    for phrase in phrases:
        output = strip_single_phrase(output, phrase, always_strip_trailing_punct=(phrase in terminal_set))

    output = re.sub(r"\s+([.,;:!?])", r"\1", output)
    output = re.sub(r"\s{2,}", " ", output).strip()

    if strip_trailing_fragments and output:
        tokens = output.split()
        while tokens:
            tail_core = re.sub(r"[^\w]", "", tokens[-1]).lower()
            if not tail_core:
                break
            is_fragment = any(len(tail_core) >= MIN_FRAGMENT_LENGTH and trigger.startswith(tail_core) for trigger in terminal_set)
            if not is_fragment:
                break
            tokens.pop()
        output = " ".join(tokens).strip()

    # Final guard: collapse stray mismatched trailing punctuation (e.g. ",.", ".?", "?.") while preserving "...".
    output = re.sub(
        r"([.,;:!?]{2,})$",
        lambda match: (
            match.group(0)
            if match.group(0) == "..."
            else ("?" if "?" in match.group(0) else ("!" if "!" in match.group(0) else match.group(0)[0]))
        ),
        output,
    )

    return output
