"""Final 4-bar mainline configuration: stem 1x5, widths 16/32/64, batch 32."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "POP909"


@dataclass(frozen=True, slots=True)
class Config:
    data_dir: Path = DATA
    out_dir: Path = field(default_factory=lambda: ROOT / "outputs")
    split_file: str = "split.json"
    bars: int = 4
    steps_per_bar: int = 16
    hop_bars: int = 2
    pitches: int = 88
    pitch_low: int = 21
    batch_size: int = 32
    workers: int = 0
    epochs: int = 30
    max_steps: int = 0
    lr: float = 2e-4
    weight_decay: float = 1e-4
    seed: int = 20262315
    device: str = "cuda"
    log_every: int = 50
    ot_pair: bool = True
    logit_t: bool = True

    @property
    def steps(self) -> int:
        return self.bars * self.steps_per_bar

    @property
    def split_path(self) -> Path:
        return self.data_dir / self.split_file

    def with_(self, **changes: object) -> Config:
        return replace(self, **changes)
