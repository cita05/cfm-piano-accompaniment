"""Convert piano rolls to note events, MIDI files, and simple listening audio."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pretty_midi


@dataclass(frozen=True, slots=True)
class NoteEvent:
    pitch: int
    start: float
    end: float
    velocity: int


def roll_to_notes(
    roll: np.ndarray,
    t0: float,
    t1: float,
    *,
    threshold: float = 0.5,
    min_steps: int = 1,
    pitch_low: int = 0,
) -> list[NoteEvent]:
    """Turn a ``(pitch, step)`` roll into note events within ``[t0, t1]``."""
    active = roll >= threshold
    steps = roll.shape[1]
    duration = max(t1 - t0, 1e-6)
    pad = np.pad(active.astype(np.int8), ((0, 0), (1, 1)))
    diff = np.diff(pad, axis=1)
    out: list[NoteEvent] = []
    for pitch in range(roll.shape[0]):
        for s0, s1 in zip(np.flatnonzero(diff[pitch] == 1), np.flatnonzero(diff[pitch] == -1)):
            if s1 - s0 < min_steps:
                continue
            out.append(
                NoteEvent(
                    pitch=int(pitch) + pitch_low,
                    start=t0 + float(s0) / steps * duration,
                    end=t0 + float(s1) / steps * duration,
                    velocity=int(40 + 80 * np.clip(roll[pitch, s0:s1].mean(), 0, 1)),
                )
            )
    return out


def write_midi(path: Path, tracks: dict[str, list[NoteEvent]]) -> None:
    """Write one MIDI file with one instrument per track."""
    pm = pretty_midi.PrettyMIDI()
    for name, notes in tracks.items():
        inst = pretty_midi.Instrument(program=0, name=name)
        inst.notes = [
            pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end)
            for n in notes
        ]
        pm.instruments.append(inst)
    path.parent.mkdir(parents=True, exist_ok=True)
    pm.write(str(path))


def _midi_hz(pitch: int) -> float:
    return 440.0 * 2 ** ((pitch - 69) / 12)


def synth_notes(
    notes: list[NoteEvent],
    duration: float,
    *,
    sr: int = 22_050,
    gain: float = 0.16,
    bright: float = 1.0,
) -> np.ndarray:
    """Additive-piano-ish synth; intended for quick listening, not production audio."""
    y = np.zeros(int(duration * sr) + 1, dtype=np.float32)
    harmonics = (1.0, 0.42 * bright, 0.20 * bright, 0.10 * bright, 0.05 * bright)
    for n in notes:
        i0, i1 = int(n.start * sr), min(len(y), int(n.end * sr))
        if i1 <= i0:
            continue
        t = np.arange(i1 - i0, dtype=np.float32) / sr
        length = max(t[-1], 1e-6)
        phase = 2 * np.pi * _midi_hz(n.pitch) * t
        tone = sum(float(a) * np.sin((k + 1) * phase) for k, a in enumerate(harmonics))
        attack = np.minimum(1.0, t / 0.006)
        release = np.minimum(1.0, (length - t) / 0.04)
        env = attack * release * np.exp(-t * 2.0)
        y[i0:i1] += gain * (n.velocity / 127) * tone * env
    return np.tanh(y).astype(np.float32)


def write_wav(path: Path, audio: np.ndarray, *, sr: int = 22_050) -> None:
    """Write mono 16-bit PCM WAV using only the standard library."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(audio, -1, 1)
    data = (pcm * 32767).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sr)
        f.writeframes(data.tobytes())
