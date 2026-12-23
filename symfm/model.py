"""Final mainline 1x5 conditional U-Net (widths 16 / 32 / 64)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def sep(c: int, out: int, k: int = 3, s: int = 1, p: int = 1) -> nn.Sequential:
    """Depthwise-separable convolution used by blocks and both resampling paths."""
    return nn.Sequential(
        nn.Conv2d(c, c, k, s, p, groups=c),
        nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, out, 1),
    )


class Block(nn.Module):
    def __init__(self, c: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.GroupNorm(8, c), nn.SiLU(), sep(c, c),
            nn.GroupNorm(8, c), nn.SiLU(), sep(c, c),
        )

    def forward(self, x: Tensor) -> Tensor:
        return x + self.body(x)


class FourierTime(nn.Module):
    def __init__(self, c: int, width: int = 16) -> None:
        super().__init__()
        self.register_buffer("freq", torch.exp(torch.linspace(0.0, math.log(8.0), width // 2)), False)
        self.proj = nn.Linear(width, c)

    def forward(self, t: Tensor) -> Tensor:
        phase = 2 * math.pi * t[:, None] * self.freq
        return self.proj(torch.cat((phase.sin(), phase.cos()), dim=-1))


class ConditionalUNet(nn.Module):
    """Predict ``(B,1,P,S)`` velocity from ``(x_t, melody, chord, t)``."""

    def __init__(self) -> None:
        super().__init__()
        ch = (16, 32, 64)
        self.time_embed = FourierTime(ch[-1])
        self.stem = nn.Conv2d(3, ch[0], (1, 5), padding=(0, 2))
        self.enc = nn.ModuleList(Block(c) for c in ch)
        self.down = nn.ModuleList(sep(c, c * 2, 4, 2, 1) for c in ch[:-1])
        self.mid = Block(ch[-1])
        self.up = nn.ModuleList(sep(c * 3, c) for c in reversed(ch[:-1]))
        self.dec = nn.ModuleList(Block(c) for c in reversed(ch[:-1]))
        self.head = nn.Conv2d(ch[0], 1, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: Tensor, melody: Tensor, t: Tensor, chord: Tensor | None = None) -> Tensor:
        h = self.stem(torch.cat((x, melody, chord if chord is not None else torch.zeros_like(melody)), dim=1))
        skips = []
        for block, down in zip(self.enc[:-1], self.down):
            skips.append(h := block(h))
            h = down(h)
        h = self.mid(self.enc[-1](h)) + self.time_embed(t)[:, :, None, None]
        for up, dec, skip in zip(self.up, self.dec, reversed(skips)):
            h = dec(up(torch.cat((F.interpolate(h, size=skip.shape[-2:], mode="nearest"), skip), dim=1)))
        return self.head(h)
