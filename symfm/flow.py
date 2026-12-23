"""Euler sampler for conditional linear flow matching."""

from __future__ import annotations

import torch
from torch import Tensor


def sample(
    model: torch.nn.Module,
    melody: Tensor,
    steps: int,
    *,
    chord: Tensor | None = None,
    score_fn=None,
    guidance_scale: float = 0.0,
) -> Tensor:
    """Sample a ``(B, 1, P, S)`` roll with optional differentiable guidance."""
    b = melody.shape[0]
    x = torch.randn((b, 1, *melody.shape[-2:]), device=melody.device, dtype=melody.dtype)
    for i in range(steps):
        t = torch.full((b,), i / steps, device=melody.device)
        with torch.no_grad():
            v = model(x, melody, t, chord)
        if score_fn is not None and guidance_scale:
            with torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                grad = torch.autograd.grad(score_fn(xg).mean(), xg)[0]
            v = v + guidance_scale * grad / grad.flatten(1).norm(dim=1).view(-1, 1, 1, 1).clamp_min(1e-8)
        x = x + v / steps
    return x.clamp_(0, 1)
