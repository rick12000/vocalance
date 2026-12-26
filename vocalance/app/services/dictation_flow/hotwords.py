from __future__ import annotations

import re
from typing import Sequence

MAX_HOTWORD_LENGTH = 80
MAX_HOTWORD_COUNT = 500
DICTIONARY_PROMPT_SUFFIX = "\n\nCustom Dictionary (use these exact spellings when they appear in the text): "


class HotwordValidationError(ValueError):
    """Raised when a hotword list cannot be stored or applied."""


def parse_hotword_text(text: str) -> list[str]:
    """Parse editor text into a deduplicated list of words or multi-word phrases.

    Blank lines are ignored. Internal whitespace and symbols (such as ``/``,
    ``+``, ``.``, ``-``) are allowed so technical phrases like
    ``React Server Components`` or ``CI/CD`` can be stored directly.
    Deduplication is case-sensitive and keeps the first occurrence.

    Raises:
        HotwordValidationError: The list exceeds length or count limits.
    """
    seen: set[str] = set()
    kept: list[str] = []
    non_blank = 0
    for line_number, raw in enumerate(text.splitlines(), start=1):
        entry = " ".join(raw.strip().split())
        if not entry:
            continue
        non_blank += 1
        if non_blank > MAX_HOTWORD_COUNT:
            raise HotwordValidationError(f"Use at most {MAX_HOTWORD_COUNT} hotwords.")
        if len(entry) > MAX_HOTWORD_LENGTH:
            raise HotwordValidationError(f"Line {line_number} is longer than {MAX_HOTWORD_LENGTH} characters.")
        if entry in seen:
            continue
        seen.add(entry)
        kept.append(entry)
    return kept


def term_pattern(term: str) -> re.Pattern[str]:
    """Build a case-insensitive boundary regex for a word or multi-word term."""
    escaped = re.escape(term)
    left = r"(?<![\w])" if term[0].isalnum() or term[0] == "_" else ""
    right = r"(?![\w])" if term[-1].isalnum() or term[-1] == "_" else ""
    return re.compile(f"{left}{escaped}{right}", re.IGNORECASE)


def apply_hotword_corrections(text: str, hotwords: Sequence[str]) -> str:
    """Deterministically enforce exact spelling/casing of configured terms.

    Matches longer phrases first so multi-word entries take precedence over
    individual words. Applies across every dictation mode (including non-LLM
    modes like ``HIDDEN`` and ``TYPE``).
    """
    if not text or not hotwords:
        return text
    ordered = sorted((word for word in hotwords if word), key=len, reverse=True)
    if not ordered:
        return text
    out = text
    for term in ordered:
        pattern = term_pattern(term)
        out = pattern.sub(lambda match, rep=term: rep, out)
    return out


def format_hotwords_prompt_suffix(hotwords: Sequence[str]) -> str:
    """Format saved custom dictionary terms for LLM cleanup/amend prompts."""
    cleaned = [word.strip() for word in hotwords if word and word.strip()]
    if not cleaned:
        return ""
    return DICTIONARY_PROMPT_SUFFIX + ", ".join(cleaned)
