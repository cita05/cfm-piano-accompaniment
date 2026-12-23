"""POP909 windows: (melody, accompaniment, chord-tone mask) piano rolls."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config
from .harmony import chord_roll, load_chords
from .midi import load_song, render_pair, window_bounds


@dataclass(frozen=True, slots=True)
class Window:
    sid: str
    start_bar: int


class Pop909Accompaniment(Dataset):
    """Rolls are rendered once at construction and cached as ``uint8`` tensors."""

    def __init__(self, cfg: Config, split: str) -> None:
        ids = json.loads(cfg.split_path.read_text(encoding="utf-8"))[split]
        windows = []
        for sid in ids:
            song = load_song(cfg.data_dir, sid)
            last_start = max(0, len(song.bar_starts) - cfg.bars)
            starts = list(range(0, last_start + 1, cfg.hop_bars))
            if starts and starts[-1] != last_start:
                starts.append(last_start)
            windows.extend(Window(sid, i) for i in starts)
        shape = (len(windows), cfg.pitches, cfg.steps)
        melody = np.empty(shape, dtype=np.uint8)
        accompaniment = np.empty_like(melody)
        chord = np.empty_like(melody)
        keep = []
        n = 0
        for w in windows:
            m, a = render_pair(w.sid, w.start_bar, cfg)
            if not (m.any() and a.any()):
                continue
            melody[n], accompaniment[n] = m, a
            song = load_song(cfg.data_dir, w.sid)
            t0, t1 = window_bounds(song, w.start_bar, cfg)
            chord[n] = chord_roll(load_chords(cfg.data_dir, w.sid), t0, t1, cfg.steps, cfg.pitches, cfg.pitch_low)
            keep.append(w)
            n += 1
        self.windows = keep
        self.melody = torch.from_numpy(melody[:n].copy())
        self.accompaniment = torch.from_numpy(accompaniment[:n].copy())
        self.chord = torch.from_numpy(chord[:n].copy())

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {
            "melody": self.melody[i].float()[None],
            "accompaniment": self.accompaniment[i].float()[None],
            "chord": self.chord[i].float()[None],
        }
