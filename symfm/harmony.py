"""Chord annotations and chord-tone masks for POP909."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

_PITCH_CLASS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5,
    "F#": 6, "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


@dataclass(frozen=True, slots=True)
class ChordSpan:
    start: float
    end: float
    label: str


@lru_cache(maxsize=512)
def load_chords(data_dir: Path, sid: str) -> tuple[ChordSpan, ...]:
    """Read ``chord_midi.txt`` for one song."""
    path = Path(data_dir) / sid / "chord_midi.txt"
    spans: list[ChordSpan] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = line.split()
        if len(cols) >= 3:
            spans.append(ChordSpan(float(cols[0]), float(cols[1]), cols[2]))
    return tuple(spans)


def chord_pitch_classes(label: str) -> frozenset[int] | None:
    """Pitch classes of a chord label such as ``Ab:min`` or ``B:maj7/3``."""
    head = label.split("/")[0]
    if head == "N" or ":" not in head:
        return None
    root, quality = head.split(":", 1)
    root_pc = _PITCH_CLASS.get(root)
    if root_pc is None:
        return None

    if quality.startswith("min"):
        intervals = {0, 3, 7}
        if "7" in quality:
            intervals.add(10)
    elif quality.startswith("maj"):
        intervals = {0, 4, 7}
        if "7" in quality:
            intervals.add(11)
    elif quality == "7":
        intervals = {0, 4, 7, 10}
    elif "dim" in quality:
        intervals = {0, 3, 6}
        if "7" in quality:
            intervals.add(9)
    elif "aug" in quality:
        intervals = {0, 4, 8}
    elif quality.startswith("sus4"):
        intervals = {0, 5, 7}
    elif quality.startswith("sus2"):
        intervals = {0, 2, 7}
    else:
        intervals = {0, 4, 7}
    return frozenset((root_pc + i) % 12 for i in intervals)


def _label_at(spans: tuple[ChordSpan, ...], starts: list[float], t: float) -> str | None:
    i = bisect.bisect_right(starts, t) - 1
    if i < 0:
        return None
    return spans[i].label


def chord_roll(
    spans: tuple[ChordSpan, ...],
    t0: float,
    t1: float,
    steps: int,
    pitches: int = 128,
    pitch_low: int = 0,
) -> np.ndarray:
    """Binary ``(pitches, steps)`` mask of chord tones, aligned with the piano roll.

    Row ``p`` is active at a step when pitch class ``p % 12`` belongs to the
    chord sounding at that step.  Steps with no chord annotation stay silent.
    """
    roll = np.zeros((pitches, steps), dtype=np.uint8)
    if not spans:
        return roll
    starts = [s.start for s in spans]
    duration = max(t1 - t0, 1e-6)
    masks: dict[str, np.ndarray] = {}
    for step in range(steps):
        label = _label_at(spans, starts, t0 + (step + 0.5) / steps * duration)
        key = label or ""
        if key not in masks:
            classes = chord_pitch_classes(key) if key else None
            masks[key] = (
                np.zeros(pitches, dtype=np.uint8)
                if not classes
                else np.fromiter((int((p + pitch_low) % 12 in classes) for p in range(pitches)), dtype=np.uint8, count=pitches)
            )
        roll[:, step] = masks[key]
    return roll


