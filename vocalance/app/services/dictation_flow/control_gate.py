from __future__ import annotations

from collections import deque
from typing import Literal, Optional, Union, get_args

from pydantic import BaseModel, ConfigDict

from vocalance.app.config.app_config import DictationConfig
from vocalance.app.events.core_events import RecognizedWord
from vocalance.app.events.dictation_events import DictationModifierId

ControlAction = Union[Literal["stop", "pause"], DictationModifierId]

BYTES_PER_SAMPLE = 2


class ControlSpan(BaseModel):
    model_config = ConfigDict(frozen=True)

    action: ControlAction
    cut_start: float
    cut_end: float


class ReleasedAudio(BaseModel):
    model_config = ConfigDict(frozen=True)

    pcm_bytes: bytes
    sample_rate: int
    action: Optional[ControlAction] = None


class HeldAudio(BaseModel):
    chunks: list[bytes]
    sample_rate: int
    utterance_id: Optional[int] = None
    words: Optional[list[RecognizedWord]] = None

    @property
    def awaiting_verdict(self) -> bool:
        return self.utterance_id is not None and self.words is None


def find_control_words(words: list[RecognizedWord], config: DictationConfig) -> list[ControlSpan]:
    spoken = [word.word.lower() for word in words]
    utterance = " ".join(spoken)
    for action, trigger in (("stop", config.stop_trigger), ("pause", config.pause_trigger)):
        if utterance == trigger.lower():
            return [ControlSpan(action=action, cut_start=0.0, cut_end=float("inf"))]

    phrases = [
        (modifier, getattr(config, f"modifier_{modifier}_phrase").lower().split()) for modifier in get_args(DictationModifierId)
    ]
    phrases.sort(key=lambda item: len(item[1]), reverse=True)

    matches: list[tuple[DictationModifierId, int, int]] = []
    index = 0
    while index < len(spoken):
        for modifier, phrase in phrases:
            if phrase and spoken[index : index + len(phrase)] == phrase:
                matches.append((modifier, index, index + len(phrase)))
                index += len(phrase)
                break
        else:
            index += 1

    only_control_words = sum(end - start for _, start, end in matches) == len(words)

    spans: list[ControlSpan] = []
    for modifier, start, end in matches:
        cut_start, cut_end = 0.0, float("inf")
        if not only_control_words and start > 0:
            cut_start = (words[start - 1].end + words[start].start) / 2
        if not only_control_words and end < len(words):
            cut_end = (words[end - 1].end + words[end].start) / 2
        spans.append(ControlSpan(action=modifier, cut_start=cut_start, cut_end=cut_end))
    return spans


def byte_offset(seconds: float, sample_rate: int, length: int) -> int:
    return int(min(seconds * sample_rate, length // BYTES_PER_SAMPLE)) * BYTES_PER_SAMPLE


class DictationControlGate:
    def __init__(self, config: DictationConfig, pre_roll_chunks: int) -> None:
        self.config = config
        self.lead_chunks = max(0, pre_roll_chunks - 1)
        self.pre_roll: deque[bytes] = deque()
        self.open_chunks: list[bytes] = []
        self.queue: deque[HeldAudio] = deque()

    @property
    def busy(self) -> bool:
        return bool(self.open_chunks) or any(block.utterance_id is not None for block in self.queue)

    def feed_chunk(
        self, pcm_bytes: bytes, sample_rate: int, in_utterance: bool, closed_utterance_id: Optional[int]
    ) -> list[ReleasedAudio]:
        if in_utterance or closed_utterance_id is not None:
            if not self.open_chunks:
                self.open_chunks = list(self.pre_roll)
                self.pre_roll.clear()
            self.open_chunks.append(pcm_bytes)
            if closed_utterance_id is not None:
                self.queue.append(HeldAudio(chunks=self.open_chunks, sample_rate=sample_rate, utterance_id=closed_utterance_id))
                self.open_chunks = []
        else:
            if self.open_chunks:
                self.queue.append(HeldAudio(chunks=self.open_chunks, sample_rate=sample_rate))
                self.open_chunks = []
            self.pre_roll.append(pcm_bytes)
            if len(self.pre_roll) > self.lead_chunks:
                self.queue.append(HeldAudio(chunks=[self.pre_roll.popleft()], sample_rate=sample_rate))
        return self.release()

    def resolve(self, utterance_id: int, words: list[RecognizedWord]) -> list[ReleasedAudio]:
        if not any(block.utterance_id == utterance_id for block in self.queue):
            return []
        for block in self.queue:
            if not block.awaiting_verdict:
                continue
            if block.utterance_id == utterance_id:
                block.words = words
                break
            block.words = []
        return self.release()

    def flush(self) -> bytes:
        held = [chunk for block in self.queue for chunk in block.chunks]
        audio = b"".join([*held, *self.open_chunks, *self.pre_roll])
        self.discard_all()
        return audio

    def discard_closed(self) -> None:
        self.queue.clear()

    def discard_all(self) -> None:
        self.discard_closed()
        self.open_chunks = []
        self.pre_roll.clear()

    def release(self) -> list[ReleasedAudio]:
        released: list[ReleasedAudio] = []
        while self.queue and not self.queue[0].awaiting_verdict:
            released.extend(self.split_block(self.queue.popleft()))
        return released

    def split_block(self, block: HeldAudio) -> list[ReleasedAudio]:
        audio = b"".join(block.chunks)
        released: list[ReleasedAudio] = []
        position = 0
        for span in find_control_words(words=block.words or [], config=self.config):
            cut_start = max(position, byte_offset(span.cut_start, block.sample_rate, len(audio)))
            released.append(ReleasedAudio(pcm_bytes=audio[position:cut_start], sample_rate=block.sample_rate, action=span.action))
            position = max(position, byte_offset(span.cut_end, block.sample_rate, len(audio)))
        if position < len(audio):
            released.append(ReleasedAudio(pcm_bytes=audio[position:], sample_rate=block.sample_rate))
        return released
