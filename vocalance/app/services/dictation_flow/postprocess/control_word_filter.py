from __future__ import annotations

import re
from typing import Iterable, get_args

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.events.dictation_events import DictationModifierId

MIN_FRAGMENT_LENGTH = 2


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


def strip_control_words(
    text: str,
    control_phrases: Iterable[str],
    terminal_triggers: Iterable[str] = (),
    *,
    strip_trailing_fragments: bool = False,
) -> str:
    """Remove spoken control words and optionally trailing partial trigger fragments."""
    if not text:
        return text

    output = text
    phrases = sorted(
        {" ".join(phrase.lower().split()) for phrase in control_phrases if phrase and phrase.strip()},
        key=len,
        reverse=True,
    )
    for phrase in phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        output = pattern.sub("", output)

    output = re.sub(r"\s+([.,;:!?])", r"\1", output)
    output = re.sub(r"\s{2,}", " ", output).strip()

    if strip_trailing_fragments and output:
        triggers = [trigger.lower().strip() for trigger in terminal_triggers if trigger and trigger.strip()]
        tokens = output.split()
        while tokens:
            tail_core = re.sub(r"[^\w]", "", tokens[-1]).lower()
            if not tail_core:
                break
            is_fragment = any(len(tail_core) >= MIN_FRAGMENT_LENGTH and trigger.startswith(tail_core) for trigger in triggers)
            if not is_fragment:
                break
            tokens.pop()
        output = " ".join(tokens).strip()

    return output
