"""POP909 MIDI parsing and piano-roll rendering."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pretty_midi

from .config import Config

TRACKS = ("MELODY", "PIANO")


@dataclass(frozen=True, slots=True)
class Note:
    pitch: int
    onset: float
    offset: float


@dataclass(frozen=True, slots=True)
class Song:
    sid: str
    notes: dict[str, tuple[Note, ...]]
    bar_starts: tuple[float, ...]
    end_time: float


def _beat_rows(path: Path) -> list[tuple[float, int]]:
    """Return ``(seconds, bar_flag)`` rows from ``beat_midi.txt``."""
    rows: list[tuple[float, int]] = []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        cols = line.split()
        if len(cols) >= 3:
            rows.append((float(cols[0]), int(float(cols[-1]))))
    return rows


@lru_cache(maxsize=256)
def load_song(data_dir: Path, sid: str) -> Song:
    """Load one POP909 song; cached by path and song id."""
    midi = pretty_midi.PrettyMIDI(str(data_dir / sid / f"{sid}.mid"))
    notes: dict[str, tuple[Note, ...]] = {}
    for inst in midi.instruments:
        name = inst.name.strip().upper()
        if name not in TRACKS:
            continue
        notes[name] = tuple(
            Note(n.pitch, n.start, n.end) for n in inst.notes
        )
    rows = _beat_rows(data_dir / sid / "beat_midi.txt")
    bar_starts = tuple(t for t, flag in rows if flag == 1)
    return Song(sid, notes, bar_starts, float(midi.get_end_time()))


def window_bounds(song: Song, start_bar: int, cfg: Config) -> tuple[float, float]:
    """Return ``(t0, t1)``; the final window closes at the MIDI end time."""
    if start_bar < 0 or start_bar >= len(song.bar_starts):
        raise IndexError(f"{song.sid}: window {start_bar} exceeds {len(song.bar_starts)} bars")
    t0 = song.bar_starts[start_bar]
    end = start_bar + cfg.bars
    t1 = song.bar_starts[end] if end < len(song.bar_starts) else song.end_time
    return t0, t1


def render_roll(
    song: Song,
    track: str,
    start_bar: int,
    cfg: Config,
) -> np.ndarray:
    """Render one ``cfg.bars``-bar window as a ``(pitches, steps)`` piano roll."""
    t0, t1 = window_bounds(song, start_bar, cfg)
    duration = max(t1 - t0, 1e-6)
    roll = np.zeros((cfg.pitches, cfg.steps), dtype=np.float32)
    hi = cfg.pitch_low + cfg.pitches

    for note in song.notes.get(track, ()):
        if not (cfg.pitch_low <= note.pitch < hi):
            continue
        onset, offset = max(note.onset, t0), min(note.offset, t1)
        if offset <= onset:
            continue
        s0 = int((onset - t0) / duration * cfg.steps)
        s1 = min(cfg.steps, int(np.ceil((offset - t0) / duration * cfg.steps)))
        roll[note.pitch - cfg.pitch_low, s0:s1] = 1.0
    return roll


def render_pair(sid: str, start_bar: int, cfg: Config) -> tuple[np.ndarray, np.ndarray]:
    song = load_song(cfg.data_dir, sid)
    return (
        render_roll(song, "MELODY", start_bar, cfg),
        render_roll(song, "PIANO", start_bar, cfg),
    )
