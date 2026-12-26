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
DEFAULT_FROM_FRAME = 0
DEFAULT_MAX_SEGMENT_SECONDS = 30.0
DEFAULT_MIN_CHUNK_SECONDS = 15.0
DEFAULT_SEARCH_SECONDS = 4.0
DEFAULT_PAUSE_WINDOW_MS = 100
DEFAULT_PAUSE_ENERGY_RATIO = 0.5
DEFAULT_TAIL_ALLOWANCE_SECONDS = 0.5
DEFAULT_BG_PAUSE_WINDOW_MS = 350
DEFAULT_BG_PAUSE_RMS_RATIO = 0.15
DEFAULT_BG_PAUSE_MIN_RMS = 0.008
DEFAULT_LIVE_TAIL_GUARD_SECONDS = 2.5
DEFAULT_SCAN_INTERVAL_SECONDS = 0.5

# Unspaced CJK characters/punctuation so mixed or CJK segments never get spurious spaces.
UNSPACED_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u3000-\u303f\uff00-\uff65\ufe10-\ufe1f\ufe30-\ufe4f]$")
STARTS_UNSPACED_CJK_RE = re.compile(
    r"^[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\u3000-\u303f\uff00-\uff65\ufe10-\ufe1f\ufe30-\ufe4f]"
)


def frame_energies(samples: np.ndarray, frame_samples: int) -> np.ndarray:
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
    from_frame: int = DEFAULT_FROM_FRAME,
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


def find_pause_cut(
    samples: np.ndarray,
    earliest: int,
    limit: int,
    frame_samples: int,
    window_frames: int,
    pause_energy_ratio: float,
) -> int:
    """Return sample index to cut at inside ``[earliest, limit]``; falls back to ``limit``."""
    region = samples[earliest:limit]
    energies = frame_energies(region, frame_samples)
    found = find_quietest_energy_window(energies, window_frames)
    if found is None:
        return limit
    quietest_energy, boundary_energy, mid_frame = found
    if quietest_energy >= boundary_energy * pause_energy_ratio:
        return limit
    return earliest + mid_frame * frame_samples


def compute_fallback_cap_cut(
    samples: np.ndarray,
    sample_rate: int,
    max_samples: int,
    search_seconds: float,
    pause_window_ms: int,
    energy_ratio: float,
) -> int:
    """Find the quietest fallback split point in the trailing window before ``max_samples``."""
    frame_samples = max(1, int(round(FRAME_SECONDS * sample_rate)))
    window_frames = max(1, int(round((pause_window_ms / 1000.0) / FRAME_SECONDS)))
    search_samples = max(1, min(int(round(search_seconds * sample_rate)), max_samples - 1))
    earliest = max(frame_samples * window_frames, max_samples - search_samples)
    return find_pause_cut(samples, earliest, max_samples, frame_samples, window_frames, energy_ratio)


def find_sustained_pause_cut(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    min_samples: int,
    max_samples: int,
    pause_window_ms: int = DEFAULT_BG_PAUSE_WINDOW_MS,
    rms_ratio: float = DEFAULT_BG_PAUSE_RMS_RATIO,
    min_rms: float = DEFAULT_BG_PAUSE_MIN_RMS,
) -> Optional[int]:
    """Find the midpoint of the longest sustained quiet pause inside ``[min_samples, max_samples]``.

    Used for proactive background chunk sealing while the user is still speaking:
    only cuts at a clear inter-phrase pause whose RMS stays at or below
    ``max(min_rms, rms_ratio * p90_speech_rms)``. Returns ``None`` if no
    qualifying pause exists yet.
    """
    limit = min(int(samples.size), max_samples)
    if limit <= min_samples or min_samples < 0:
        return None

    frame_samples = max(1, int(round(FRAME_SECONDS * sample_rate)))
    window_frames = max(1, int(round((pause_window_ms / 1000.0) / FRAME_SECONDS)))
    energies = frame_energies(samples[:limit], frame_samples)
    if energies.size == 0:
        return None

    frame_rms = np.sqrt(energies / float(frame_samples))
    speech_rms = float(np.percentile(frame_rms, 90))
    if speech_rms < min_rms * 2.0:
        return None

    threshold = max(min_rms, speech_rms * rms_ratio)
    start_frame = min(int(energies.size), max(0, min_samples // frame_samples))
    end_frame = int(energies.size)
    if end_frame - start_frame < window_frames:
        return None

    best_start = -1
    best_len = 0
    run_start = -1
    for idx in range(start_frame, end_frame):
        if frame_rms[idx] <= threshold:
            if run_start < 0:
                run_start = idx
        elif run_start >= 0:
            run_len = idx - run_start
            if run_len >= window_frames and run_len >= best_len:
                best_start = run_start
                best_len = run_len
            run_start = -1

    if run_start >= 0:
        run_len = end_frame - run_start
        if run_len >= window_frames and run_len >= best_len:
            best_start = run_start
            best_len = run_len

    if best_start < 0:
        return None

    mid_frame = best_start + (best_len // 2)
    return mid_frame * frame_samples


def split_at_pauses(
    samples: np.ndarray,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    *,
    max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS,
    search_seconds: float = DEFAULT_SEARCH_SECONDS,
    pause_window_ms: int = DEFAULT_PAUSE_WINDOW_MS,
    pause_energy_ratio: float = DEFAULT_PAUSE_ENERGY_RATIO,
    tail_allowance_seconds: float = DEFAULT_TAIL_ALLOWANCE_SECONDS,
) -> list[np.ndarray]:
    """Split float32 mono PCM into disjoint chunks at quiet pauses before the length cap.

    Audio shorter than ``max_segment_seconds + tail_allowance_seconds`` is returned
    as a single chunk so short utterances always keep full bidirectional context.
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
            cut = find_pause_cut(samples, earliest, limit, frame_samples, window_frames, pause_energy_ratio)
        segments.append(samples[start:cut])
        start = cut

    segments.append(samples[start:])
    return segments


def needs_space_between(left: str, right: str) -> bool:
    if not left or not right:
        return False
    if left[-1].isspace() or right[0].isspace():
        return False
    if UNSPACED_CJK_RE.search(left) and STARTS_UNSPACED_CJK_RE.search(right):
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
        out += f" {piece}" if needs_space_between(out, piece) else piece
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
    group_id: int = 0


@dataclass
class AudioSpan:
    samples: np.ndarray  # float32 mono in [-1.0, 1.0]
    sample_rate: int
    modifiers: set[DictationModifierId] = field(default_factory=set)
    explicit_modifiers: set[DictationModifierId] = field(default_factory=set)
    group_id: int = 0

    @property
    def duration_seconds(self) -> float:
        return float(self.samples.size) / float(self.sample_rate) if self.sample_rate > 0 else 0.0


class SessionAudioBuffer:
    """Thread-safe in-memory 16 kHz mono int16 buffer with exact modifier span boundaries,
    timestamped audio excision (so spoken control words never reach the ASR model), and
    pause-aware prefix sealing for incremental background pre-decoding.

    16 kHz mono int16 consumes 32 KB/s; with background pre-decoding enabled, sealed
    chunks are freed as soon as they are popped so RAM stays bounded across long sessions.
    """

    def __init__(self, sample_rate: int = DEFAULT_SAMPLE_RATE) -> None:
        self.sample_rate = sample_rate
        self.lock = threading.RLock()
        self.chunks: list[BufferedChunk] = []
        self.total_sample_count = 0
        self.next_group_id = 1
        self.last_scan_safe_end = 0
        self.markers: list[SpanMarker] = [SpanMarker(start_sample=0, group_id=0)]

    def reset(self, initial_modifiers: set[DictationModifierId] | None = None) -> None:
        mods = set(initial_modifiers) if initial_modifiers else set()
        with self.lock:
            self.chunks.clear()
            self.total_sample_count = 0
            self.next_group_id = 1
            self.last_scan_safe_end = 0
            self.markers = [SpanMarker(start_sample=0, modifiers=mods, explicit_modifiers=set(), group_id=0)]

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
        with self.lock:
            self.chunks.append(BufferedChunk(samples=samples, start_ts=start_ts, end_ts=timestamp))
            self.total_sample_count += int(samples.size)

    def start_span(
        self,
        modifiers: set[DictationModifierId],
        explicit_modifiers: set[DictationModifierId],
    ) -> None:
        with self.lock:
            group_id = self.next_group_id
            self.next_group_id += 1
            self.markers.append(
                SpanMarker(
                    start_sample=self.total_sample_count,
                    modifiers=set(modifiers),
                    explicit_modifiers=set(explicit_modifiers),
                    group_id=group_id,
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

        with self.lock:
            new_chunks: list[BufferedChunk] = []
            removed_ranges: list[tuple[int, int]] = []
            old_cursor = 0
            new_cursor = 0
            cut_new_pos: Optional[int] = None

            for chunk in self.chunks:
                sample_count = int(chunk.samples.size)
                chunk_old_start = old_cursor
                chunk_old_end = old_cursor + sample_count
                old_cursor = chunk_old_end

                if chunk.start_ts is None or chunk.end_ts is None or chunk.end_ts <= cut_start_ts or chunk.start_ts >= cut_end_ts:
                    new_chunks.append(chunk)
                    new_cursor += sample_count
                    continue

                span_dur = chunk.end_ts - chunk.start_ts
                if span_dur <= 0.0:
                    removed_ranges.append((chunk_old_start, chunk_old_end))
                    if cut_new_pos is None:
                        cut_new_pos = new_cursor
                    continue

                frac_start = max(0.0, min(1.0, (cut_start_ts - chunk.start_ts) / span_dur))
                frac_end = max(0.0, min(1.0, (cut_end_ts - chunk.start_ts) / span_dur))
                drop_start = int(round(frac_start * sample_count))
                drop_end = int(round(frac_end * sample_count))

                if drop_end <= drop_start:
                    new_chunks.append(chunk)
                    new_cursor += sample_count
                    continue

                if drop_start > 0:
                    prefix = chunk.samples[:drop_start]
                    prefix_end_ts = chunk.start_ts + (drop_start / float(sample_count)) * span_dur
                    new_chunks.append(BufferedChunk(samples=prefix, start_ts=chunk.start_ts, end_ts=prefix_end_ts))
                    new_cursor += drop_start

                if cut_new_pos is None:
                    cut_new_pos = new_cursor
                removed_ranges.append((chunk_old_start + drop_start, chunk_old_start + drop_end))

                if drop_end < sample_count:
                    suffix = chunk.samples[drop_end:]
                    suffix_start_ts = chunk.start_ts + (drop_end / float(sample_count)) * span_dur
                    new_chunks.append(BufferedChunk(samples=suffix, start_ts=suffix_start_ts, end_ts=chunk.end_ts))
                    new_cursor += sample_count - drop_end

            removed_samples = sum(end - start for start, end in removed_ranges)
            if removed_samples > 0:
                updated_markers: list[SpanMarker] = []
                for marker in self.markers:
                    mapped = marker.start_sample
                    shift = 0
                    for range_start, range_end in removed_ranges:
                        if range_end <= mapped:
                            shift += range_end - range_start
                        elif range_start < mapped < range_end:
                            shift += mapped - range_start
                            break
                        else:
                            break
                    updated_markers.append(
                        SpanMarker(
                            start_sample=max(0, mapped - shift),
                            modifiers=marker.modifiers,
                            explicit_modifiers=marker.explicit_modifiers,
                            group_id=marker.group_id,
                        )
                    )
                self.chunks = new_chunks
                self.total_sample_count = new_cursor
                self.markers = updated_markers
                self.last_scan_safe_end = 0

            if marker_at_cut is not None:
                mods, explicit_mods = marker_at_cut
                insert_pos = self.total_sample_count if cut_new_pos is None else cut_new_pos
                group_id = self.next_group_id
                self.next_group_id += 1
                new_marker = SpanMarker(
                    start_sample=insert_pos,
                    modifiers=set(mods),
                    explicit_modifiers=set(explicit_mods),
                    group_id=group_id,
                )
                self.markers.append(new_marker)
                self.markers.sort(key=lambda marker: marker.start_sample)

            return removed_samples

    def truncate_from(self, ts: float) -> int:
        """Drop all buffered audio at or after wall-clock timestamp ``ts``."""
        return self.excise_time_range(ts, math.inf)

    def total_samples(self) -> int:
        with self.lock:
            return self.total_sample_count

    def duration_seconds(self) -> float:
        with self.lock:
            return float(self.total_sample_count) / float(self.sample_rate)

    def slice_prefix_int16_locked(self, count: int) -> np.ndarray:
        """Copy the first ``count`` int16 samples without modifying the buffer."""
        parts: list[np.ndarray] = []
        remaining = count
        for chunk in self.chunks:
            if remaining <= 0:
                break
            sample_count = int(chunk.samples.size)
            if sample_count <= remaining:
                parts.append(chunk.samples)
                remaining -= sample_count
            else:
                parts.append(chunk.samples[:remaining])
                remaining = 0
        if not parts:
            return np.empty(0, dtype=np.int16)
        return np.concatenate(parts)

    def pop_prefix_locked(self, cut_samples: int, *, drop_leading_marker: bool) -> AudioSpan:
        """Remove and return the first ``cut_samples`` as an ``AudioSpan`` preserving timestamps."""
        lead = self.markers[0]
        parts: list[np.ndarray] = []
        new_chunks: list[BufferedChunk] = []
        remaining = cut_samples

        for chunk in self.chunks:
            sample_count = int(chunk.samples.size)
            if remaining <= 0:
                new_chunks.append(chunk)
                continue
            if sample_count <= remaining:
                parts.append(chunk.samples)
                remaining -= sample_count
                continue
            parts.append(chunk.samples[:remaining])
            suffix = chunk.samples[remaining:]
            suffix_start_ts: Optional[float] = None
            if chunk.start_ts is not None and chunk.end_ts is not None and sample_count > 0:
                suffix_start_ts = chunk.start_ts + (remaining / float(sample_count)) * (chunk.end_ts - chunk.start_ts)
            new_chunks.append(BufferedChunk(samples=suffix, start_ts=suffix_start_ts, end_ts=chunk.end_ts))
            remaining = 0

        popped_int16 = np.concatenate(parts) if parts else np.empty(0, dtype=np.int16)
        actual_popped = int(popped_int16.size)
        self.chunks = new_chunks
        self.total_sample_count = max(0, self.total_sample_count - actual_popped)
        self.last_scan_safe_end = 0

        source_markers = self.markers[1:] if drop_leading_marker and len(self.markers) > 1 else self.markers
        self.markers = [
            SpanMarker(
                start_sample=max(0, marker.start_sample - actual_popped),
                modifiers=marker.modifiers,
                explicit_modifiers=marker.explicit_modifiers,
                group_id=marker.group_id,
            )
            for marker in source_markers
        ]

        float_samples = np.ascontiguousarray(popped_int16.astype(np.float32) * INT16_SCALE)
        return AudioSpan(
            samples=float_samples,
            sample_rate=self.sample_rate,
            modifiers=set(lead.modifiers),
            explicit_modifiers=set(lead.explicit_modifiers),
            group_id=lead.group_id,
        )

    def pop_ready_span(
        self,
        *,
        min_chunk_seconds: float = DEFAULT_MIN_CHUNK_SECONDS,
        max_segment_seconds: float = DEFAULT_MAX_SEGMENT_SECONDS,
        pause_window_ms: int = DEFAULT_BG_PAUSE_WINDOW_MS,
        pause_rms_ratio: float = DEFAULT_BG_PAUSE_RMS_RATIO,
        pause_min_rms: float = DEFAULT_BG_PAUSE_MIN_RMS,
        fallback_search_seconds: float = DEFAULT_SEARCH_SECONDS,
        fallback_pause_window_ms: int = DEFAULT_PAUSE_WINDOW_MS,
        fallback_energy_ratio: float = DEFAULT_PAUSE_ENERGY_RATIO,
        live_tail_guard_seconds: float = DEFAULT_LIVE_TAIL_GUARD_SECONDS,
        scan_interval_seconds: float = DEFAULT_SCAN_INTERVAL_SECONDS,
    ) -> Optional[AudioSpan]:
        """Pop the oldest chunk strictly older than ``live_tail_guard_seconds`` if ready.

        Never cuts inside a word when a sustained quiet pause exists inside
        ``[min_chunk_seconds, max_segment_seconds]``. Falls back to the quietest
        window inside the trailing ``fallback_search_seconds`` only when audio
        reaches ``max_segment_seconds`` continuously with no sustained pause.
        Closed modifier spans strictly behind the guard are emitted intact with
        exact modifier boundaries.
        """
        sample_rate = self.sample_rate
        if sample_rate <= 0:
            return None
        guard_samples = max(0, int(round(live_tail_guard_seconds * sample_rate)))
        min_samples = max(1, int(round(min_chunk_seconds * sample_rate)))
        max_samples = max(min_samples, int(round(max_segment_seconds * sample_rate)))
        scan_step = max(1, int(round(scan_interval_seconds * sample_rate)))

        with self.lock:
            safe_end = self.total_sample_count - guard_samples
            if safe_end <= 0 or not self.chunks:
                return None

            while len(self.markers) > 1 and self.markers[1].start_sample <= 0:
                self.markers.pop(0)

            if len(self.markers) > 1 and self.markers[1].start_sample <= safe_end:
                span_end = self.markers[1].start_sample
                if span_end <= max_samples:
                    return self.pop_prefix_locked(span_end, drop_leading_marker=True)
                prefix_f32 = self.slice_prefix_int16_locked(max_samples).astype(np.float32) * INT16_SCALE
                cut = find_sustained_pause_cut(
                    prefix_f32,
                    sample_rate,
                    min_samples=min_samples,
                    max_samples=max_samples,
                    pause_window_ms=pause_window_ms,
                    rms_ratio=pause_rms_ratio,
                    min_rms=pause_min_rms,
                )
                if cut is None:
                    cut = compute_fallback_cap_cut(
                        prefix_f32,
                        sample_rate,
                        max_samples,
                        fallback_search_seconds,
                        fallback_pause_window_ms,
                        fallback_energy_ratio,
                    )
                return self.pop_prefix_locked(cut, drop_leading_marker=False)

            search_limit = min(safe_end, max_samples)
            if len(self.markers) > 1:
                search_limit = min(search_limit, self.markers[1].start_sample)
            if search_limit < min_samples:
                return None

            force_cap = safe_end >= max_samples and (len(self.markers) == 1 or self.markers[1].start_sample >= max_samples)
            if not force_cap and (safe_end - self.last_scan_safe_end) < scan_step:
                return None
            self.last_scan_safe_end = safe_end

            prefix_f32 = self.slice_prefix_int16_locked(search_limit).astype(np.float32) * INT16_SCALE
            cut = find_sustained_pause_cut(
                prefix_f32,
                sample_rate,
                min_samples=min_samples,
                max_samples=search_limit,
                pause_window_ms=pause_window_ms,
                rms_ratio=pause_rms_ratio,
                min_rms=pause_min_rms,
            )
            if cut is not None:
                return self.pop_prefix_locked(cut, drop_leading_marker=False)

            if force_cap:
                cut = compute_fallback_cap_cut(
                    prefix_f32,
                    sample_rate,
                    max_samples,
                    fallback_search_seconds,
                    fallback_pause_window_ms,
                    fallback_energy_ratio,
                )
                return self.pop_prefix_locked(cut, drop_leading_marker=False)

            return None

    def drain_spans(self) -> list[AudioSpan]:
        """Concatenate and slice buffered audio into ordered ``AudioSpan``s, then clear."""
        with self.lock:
            if not self.chunks or self.total_sample_count == 0:
                self.chunks.clear()
                self.total_sample_count = 0
                self.last_scan_safe_end = 0
                self.markers = [SpanMarker(start_sample=0, group_id=self.next_group_id)]
                self.next_group_id += 1
                return []

            full_int16 = np.concatenate([chunk.samples for chunk in self.chunks])
            markers = list(self.markers)
            sample_rate = self.sample_rate
            self.chunks.clear()
            self.total_sample_count = 0
            self.last_scan_safe_end = 0
            self.markers = [SpanMarker(start_sample=0, group_id=self.next_group_id)]
            self.next_group_id += 1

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
                    group_id=marker.group_id,
                )
            )
        return spans
