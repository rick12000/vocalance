from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from vocalance.app.events.dictation_events import DictationModifierId

INT16_SCALE = 1.0 / 32768.0
DEFAULT_SAMPLE_RATE = 16000
FRAME_SECONDS = 0.01  # 10 ms RMS energy frames

# Unspaced CJK characters/punctuation so mixed or CJK segments never get spurious spaces.
_UNSPACED_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u3000-\u303f\uff00-\uff65\ufe10-\ufe1f\ufe30-\ufe4f]$")
_STARTS_UNSPACED_CJK_RE = re.compile(
    r"^[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u3000-\u303f\uff00-\uff65\ufe10-\ufe1f\ufe30-\ufe4f]"
)


def _frame_energies(samples: np.ndarray, frame_samples: int) -> np.ndarray:
    """Compute sum-of-squares energy per contiguous ``frame_samples`` frame."""
    frame_count = len(samples) // frame_samples
    if frame_count <= 0:
        return np.empty(0, dtype=np.float64)
    framed = samples[: frame_count * frame_samples].reshape(frame_count, frame_samples).astype(np.float64, copy=False)
    return np.sum(framed * framed, axis=1)


def find_quietest_energy_window(
    energies: np.ndarray,
    window_frames: int,
    *,
    from_frame: int = 0,
    to_frame: int | None = None,
) -> tuple[float, float, int] | None:
    """Find the quietest contiguous ``window_frames`` stretch in ``[from_frame, to_frame)``.

    Equal-energy runs (e.g., digital silence) resolve to the middle of the run.
    Returns ``(quietest_energy, boundary_energy, mid_frame)`` or ``None`` if too short.
    """
    end = len(energies) if to_frame is None else to_frame
    if window_frames <= 0 or end - from_frame < window_frames:
        return None

    window_count = end - from_frame - window_frames + 1
    quietest_energy = math.inf
    run_start = from_frame
    run_end = from_frame
    boundary_energy = float(np.sum(energies[end - window_frames : end]))

    for offset in range(window_count):
        start = from_frame + offset
        energy = float(np.sum(energies[start : start + window_frames]))
        if energy < quietest_energy:
            quietest_energy = energy
            run_start = start
            run_end = start
        elif energy == quietest_energy and run_end == start - 1:
            run_end = start

    mid_frame = (run_start + run_end + window_frames) // 2
    return quietest_energy, boundary_energy, mid_frame


def _find_pause_cut(
    samples: np.ndarray,
    earliest: int,
    limit: int,
    frame_samples: int,
    window_frames: int,
    pause_energy_ratio: float,
) -> int:
    """Return sample index to cut at inside ``[earliest, limit]``; falls back to ``limit``."""
    region = samples[earliest:limit]
    energies = _frame_energies(region, frame_samples)
    found = find_quietest_energy_window(energies, window_frames)
    if found is None:
        return limit
    quietest_energy, boundary_energy, mid_frame = found
    if quietest_energy >= boundary_energy * pause_energy_ratio:
        return limit
    return earliest + mid_frame * frame_samples


def split_at_pauses(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    max_segment_seconds: float = 30.0,
    search_seconds: float = 4.0,
    pause_window_ms: int = 100,
    pause_energy_ratio: float = 0.5,
    tail_allowance_seconds: float = 0.5,
) -> list[np.ndarray]:
    """Split float32 mono PCM into disjoint chunks at quiet pauses before the length cap.

    Audio shorter than ``max_segment_seconds + tail_allowance_seconds`` is returned
    as a single chunk so short utterances always keep full bidirectional context.
    When splitting, each cut searches the trailing ``search_seconds`` before the
    limit for the quietest contiguous ``pause_window_ms`` stretch (long enough
    that stop-consonant closures inside words are not mistaken for pauses).
    """
    if samples.size == 0:
        return []

    max_samples = max(1, int(round(max_segment_seconds * sample_rate)))
    tail_allowance = max(0, int(round(tail_allowance_seconds * sample_rate)))
    if len(samples) <= max_samples + tail_allowance:
        return [samples]

    search_samples = max(1, min(int(round(search_seconds * sample_rate)), max_samples - 1))
    frame_samples = max(1, int(round(FRAME_SECONDS * sample_rate)))
    window_frames = max(1, int(round((pause_window_ms / 1000.0) / FRAME_SECONDS)))

    segment_count = math.ceil((len(samples) - tail_allowance) / max_samples)
    segments: list[np.ndarray] = []
    start = 0

    while len(samples) - start > max_samples + tail_allowance:
        limit = start + max_samples
        segments_after_cut = segment_count - len(segments) - 1
        earliest = max(
            start + frame_samples * window_frames,
            limit - search_samples,
            len(samples) - segments_after_cut * max_samples - tail_allowance,
        )
        if earliest >= limit:
            cut = limit
        else:
            cut = _find_pause_cut(samples, earliest, limit, frame_samples, window_frames, pause_energy_ratio)
        segments.append(samples[start:cut])
        start = cut

    segments.append(samples[start:])
    return segments


def _needs_space_between(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left[-1].isspace() or right[0].isspace():
        return False
    if _UNSPACED_CJK_RE.search(left) and _STARTS_UNSPACED_CJK_RE.search(right):
        return False
    return True


def join_transcript_segments(segments: Sequence[str]) -> str:
    """Join disjoint decoded segments without injecting spaces between CJK characters."""
    out = ""
    for segment in segments:
        if not segment or not segment.strip():
            continue
        piece = segment.strip()
        if not out:
            out = piece
            continue
        out += f" {piece}" if _needs_space_between(out, piece) else piece
    return out


def resample_linear_int16(samples: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Lightweight linear resampler for mismatched capture rates."""
    if src_rate == dst_rate or samples.size == 0:
        return samples
    ratio = dst_rate / float(src_rate)
    out_len = max(1, int(round(samples.size * ratio)))
    src_positions = np.linspace(0.0, samples.size - 1, out_len, dtype=np.float64)
    resampled = np.interp(src_positions, np.arange(samples.size, dtype=np.float64), samples.astype(np.float64))
    return np.clip(np.rint(resampled), -32768, 32767).astype(np.int16)


@dataclass
class BufferedChunk:
    samples: np.ndarray
    start_ts: Optional[float] = None
    end_ts: Optional[float] = None


@dataclass
class SpanMarker:
    start_sample: int
    modifiers: set[DictationModifierId] = field(default_factory=set)
    explicit_modifiers: set[DictationModifierId] = field(default_factory=set)


@dataclass
class AudioSpan:
    samples: np.ndarray  # float32 mono in [-1.0, 1.0]
    sample_rate: int
    modifiers: set[DictationModifierId] = field(default_factory=set)
    explicit_modifiers: set[DictationModifierId] = field(default_factory=set)

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.sample_rate) if self.sample_rate > 0 else 0.0


class SessionAudioBuffer:
    """Thread-safe in-memory 16 kHz mono int16 buffer with exact modifier span boundaries
    and timestamped audio excision (so spoken control words never reach the ASR model).

    16 kHz mono int16 consumes 32 KB/s (~19 MB for a 10-minute session).
    """

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self._lock = threading.RLock()
        self._chunks: list[BufferedChunk] = []
        self._total_samples = 0
        self._markers: list[SpanMarker] = [SpanMarker(start_sample=0)]

    def reset(self, initial_modifiers: set[DictationModifierId] | None = None) -> None:
        mods = set(initial_modifiers) if initial_modifiers else set()
        with self._lock:
            self._chunks.clear()
            self._total_samples = 0
            self._markers = [SpanMarker(start_sample=0, modifiers=mods, explicit_modifiers=set())]

    def append_pcm16(self, audio_bytes: bytes, sample_rate: int, timestamp: Optional[float] = None) -> None:
        if not audio_bytes:
            return
        samples = np.frombuffer(audio_bytes, dtype=np.int16).copy()
        if samples.size == 0:
            return
        if sample_rate != self.sample_rate:
            samples = resample_linear_int16(samples, sample_rate, self.sample_rate)
        duration_s = float(samples.size) / float(self.sample_rate)
        start_ts = timestamp - duration_s if timestamp is not None else None
        with self._lock:
            self._chunks.append(BufferedChunk(samples=samples, start_ts=start_ts, end_ts=timestamp))
            self._total_samples += int(samples.size)

    def start_span(
        self,
        modifiers: set[DictationModifierId],
        explicit_modifiers: set[DictationModifierId],
    ) -> None:
        with self._lock:
            self._markers.append(
                SpanMarker(
                    start_sample=self._total_samples,
                    modifiers=set(modifiers),
                    explicit_modifiers=set(explicit_modifiers),
                )
            )

    def excise_time_range(
        self,
        cut_start_ts: float,
        cut_end_ts: float,
        *,
        marker_at_cut: Optional[tuple[set[DictationModifierId], set[DictationModifierId]]] = None,
    ) -> int:
        """Remove buffered audio falling inside ``[cut_start_ts, cut_end_ts]``.

        Shifts existing ``SpanMarker`` offsets accordingly. When ``marker_at_cut`` is
        provided, places a new span marker at the exact cut sample position (used for
        spoken modifier toggles so the modifier word itself is excised cleanly between
        the preceding and following spans).

        Returns the number of removed samples.
        """
        if cut_end_ts <= cut_start_ts:
            return 0

        with self._lock:
            new_chunks: list[BufferedChunk] = []
            removed_ranges: list[tuple[int, int]] = []
            old_cursor = 0
            new_cursor = 0
            cut_new_pos: Optional[int] = None

            for chunk in self._chunks:
                n = int(chunk.samples.size)
                chunk_old_start = old_cursor
                chunk_old_end = old_cursor + n
                old_cursor = chunk_old_end

                if chunk.start_ts is None or chunk.end_ts is None or chunk.end_ts <= cut_start_ts or chunk.start_ts >= cut_end_ts:
                    new_chunks.append(chunk)
                    new_cursor += n
                    continue

                span_dur = chunk.end_ts - chunk.start_ts
                if span_dur <= 0.0:
                    removed_ranges.append((chunk_old_start, chunk_old_end))
                    if cut_new_pos is None:
                        cut_new_pos = new_cursor
                    continue

                frac_start = max(0.0, min(1.0, (cut_start_ts - chunk.start_ts) / span_dur))
                frac_end = max(0.0, min(1.0, (cut_end_ts - chunk.start_ts) / span_dur))
                drop_start = int(round(frac_start * n))
                drop_end = int(round(frac_end * n))

                if drop_end <= drop_start:
                    new_chunks.append(chunk)
                    new_cursor += n
                    continue

                if drop_start > 0:
                    prefix = chunk.samples[:drop_start]
                    prefix_end_ts = chunk.start_ts + (drop_start / float(n)) * span_dur
                    new_chunks.append(BufferedChunk(samples=prefix, start_ts=chunk.start_ts, end_ts=prefix_end_ts))
                    new_cursor += drop_start

                if cut_new_pos is None:
                    cut_new_pos = new_cursor
                removed_ranges.append((chunk_old_start + drop_start, chunk_old_start + drop_end))

                if drop_end < n:
                    suffix = chunk.samples[drop_end:]
                    suffix_start_ts = chunk.start_ts + (drop_end / float(n)) * span_dur
                    new_chunks.append(BufferedChunk(samples=suffix, start_ts=suffix_start_ts, end_ts=chunk.end_ts))
                    new_cursor += n - drop_end

            removed_samples = sum(end - start for start, end in removed_ranges)
            if removed_samples > 0:
                updated_markers: list[SpanMarker] = []
                for marker in self._markers:
                    mapped = marker.start_sample
                    shift = 0
                    for r_start, r_end in removed_ranges:
                        if r_end <= mapped:
                            shift += r_end - r_start
                        elif r_start < mapped < r_end:
                            shift += mapped - r_start
                            break
                        else:
                            break
                    updated_markers.append(
                        SpanMarker(
                            start_sample=max(0, mapped - shift),
                            modifiers=marker.modifiers,
                            explicit_modifiers=marker.explicit_modifiers,
                        )
                    )
                self._chunks = new_chunks
                self._total_samples = new_cursor
                self._markers = updated_markers

            if marker_at_cut is not None:
                mods, explicit_mods = marker_at_cut
                insert_pos = self._total_samples if cut_new_pos is None else cut_new_pos
                new_marker = SpanMarker(
                    start_sample=insert_pos,
                    modifiers=set(mods),
                    explicit_modifiers=set(explicit_mods),
                )
                self._markers.append(new_marker)
                self._markers.sort(key=lambda m: m.start_sample)

            return removed_samples

    def truncate_from(self, ts: float) -> int:
        """Drop all buffered audio at or after wall-clock timestamp ``ts``."""
        return self.excise_time_range(ts, math.inf)

    def total_samples(self) -> int:
        with self._lock:
            return self._total_samples

    def duration_seconds(self) -> float:
        with self._lock:
            return float(self._total_samples) / float(self.sample_rate)

    def drain_spans(self) -> list[AudioSpan]:
        """Concatenate and slice buffered audio into ordered ``AudioSpan``s, then clear."""
        with self._lock:
            if not self._chunks or self._total_samples == 0:
                self._chunks.clear()
                self._total_samples = 0
                self._markers = [SpanMarker(start_sample=0)]
                return []

            full_int16 = np.concatenate([chunk.samples for chunk in self._chunks])
            markers = list(self._markers)
            sample_rate = self.sample_rate
            self._chunks.clear()
            self._total_samples = 0
            self._markers = [SpanMarker(start_sample=0)]

        full_float = np.ascontiguousarray(full_int16.astype(np.float32) * INT16_SCALE)
        total = int(full_float.size)
        spans: list[AudioSpan] = []

        for idx, marker in enumerate(markers):
            start = max(0, min(marker.start_sample, total))
            end = markers[idx + 1].start_sample if idx + 1 < len(markers) else total
            end = max(start, min(end, total))
            if end <= start:
                continue
            spans.append(
                AudioSpan(
                    samples=full_float[start:end],
                    sample_rate=sample_rate,
                    modifiers=marker.modifiers,
                    explicit_modifiers=marker.explicit_modifiers,
                )
            )
        return spans
