from __future__ import annotations

EMPTY_TEXT = ""


def is_isolated_stt_noise_fragment(text: str) -> bool:
    trimmed = text.strip()
    if not trimmed:
        return True
    if trimmed in ("?", "？", "¿", "\ufffd", ""):
        return True
    if len(trimmed) <= 2 and all(not (char.isalnum() or char == "_") for char in trimmed):
        return True
    return False


def is_likely_hallucination_fragment(text: str, prev_text: str = EMPTY_TEXT) -> bool:
    if not text or len(text) < 3:
        return False
    words: list[str] = text.split()
    if len(words) > 10:
        last_words: list[str] = words[-10:]
        unique_words: set[str] = set(last_words)
        if len(unique_words) <= 2 and all(len(word) <= 2 for word in unique_words):
            return True
    if prev_text and not any(ord(char) > 127 for char in prev_text):
        ascii_count: int = sum(1 for char in text if ord(char) < 128)
        if len(text) > 10 and ascii_count < len(text) * 0.3:
            return True
    return False
