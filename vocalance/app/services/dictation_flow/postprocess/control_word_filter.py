from __future__ import annotations

import re
from typing import Iterable, get_args

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.events.dictation_events import DictationModifierId


def active_dictation_control_phrases(config: DictationConfig) -> tuple[str, ...]:
    """Return active control phrases while dictating (stop, pause, and 9 modifiers; NOT start words)."""
    phrases = [config.stop_trigger, config.pause_trigger]
    for mod in get_args(DictationModifierId):
        phrases.append(getattr(config, f"modifier_{mod}_phrase"))
    seen: set[str] = set()
    result: list[str] = []
    for raw in phrases:
        norm = " ".join(raw.lower().split())
        if norm and norm not in seen:
            seen.add(norm)
            result.append(norm)
    result.sort(key=len, reverse=True)
    return tuple(result)


def strip_control_words(
    text: str,
    control_phrases: Iterable[str],
    terminal_triggers: Iterable[str] = (),
    *,
    strip_trailing_fragments: bool = False,
) -> str:
    """Remove spoken control words and (on stop/pause finalize) trailing partial trigger fragments."""
    if not text:
        return text

    out = text
    phrases = sorted({" ".join(p.lower().split()) for p in control_phrases if p and p.strip()}, key=len, reverse=True)
    for phrase in phrases:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", re.IGNORECASE)
        out = pattern.sub("", out)

    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()

    if strip_trailing_fragments and out:
        triggers = [t.lower().strip() for t in terminal_triggers if t and t.strip()]
        tokens = out.split()
        while tokens:
            tail_raw = tokens[-1]
            tail_core = re.sub(r"[^\w]", "", tail_raw).lower()
            if not tail_core:
                break
            is_fragment = any(len(tail_core) >= 2 and trig.startswith(tail_core) for trig in triggers)
            if is_fragment:
                tokens.pop()
            else:
                break
        out = " ".join(tokens).strip()

    return out
