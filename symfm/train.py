"""FM2 training: OT coupling, logit-normal t, batch 32."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torch import Tensor, nn
from torch.utils.data import DataLoader

from .config import Config
from .data import Pop909Accompaniment
from .model import ConditionalUNet, count_parameters

VAL_T = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
VAL_NOISE_SEED = 777


def seed_everything(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


def log(msg: str, path: Path) -> None:
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _loader(cfg: Config, split: str) -> DataLoader:
    return DataLoader(
        Pop909Accompaniment(cfg, split), batch_size=cfg.batch_size,
        shuffle=split == "train", num_workers=cfg.workers,
        pin_memory=cfg.device == "cuda", drop_last=split == "train",
    )


def _step(model: nn.Module, batch: dict[str, Tensor], cfg: Config,
          *, t: Tensor | None = None, x0: Tensor | None = None) -> Tensor:
    melody, target, chord = (batch[k].to(cfg.device, non_blocking=True) for k in ("melody", "accompaniment", "chord"))
    fresh = t is None and x0 is None
    if fresh and cfg.logit_t:
        t = torch.sigmoid(torch.randn(len(melody), device=melody.device))
    if fresh and cfg.ot_pair:
        noise = torch.randn_like(target)
        rows, _ = linear_sum_assignment(torch.cdist(noise.flatten(1), target.flatten(1)).cpu().numpy())
        x0 = noise[torch.as_tensor(rows, device=target.device)]
    t = torch.rand(len(melody), device=melody.device) if t is None else t
    x0 = torch.randn_like(target) if x0 is None else x0
    t_ = t.view(-1, 1, 1, 1)
    v = model((1 - t_) * x0 + t_ * target, melody, t, chord)
    return ((v - (target - x0)) ** 2).flatten(1).mean()


@torch.no_grad()
def _validate(model: nn.Module, loader: DataLoader, cfg: Config) -> float:
    model.eval()
    gen = torch.Generator().manual_seed(cfg.seed + VAL_NOISE_SEED)
    total = n = 0.0
    for batch in loader:
        x0 = torch.randn(batch["accompaniment"].shape, generator=gen).to(cfg.device)
        for value in VAL_T:
            t = torch.full((len(batch["melody"]),), value, device=cfg.device)
            total += _step(model, batch, cfg, t=t, x0=x0).item()
            n += 1
    model.train()
    return total / n


def run(cfg: Config, *, resume: Path | str | None = None) -> Path:
    seed_everything(cfg.seed)
    cfg = cfg.with_(device=str(torch.device(cfg.device if torch.cuda.is_available() else "cpu")))
    out = cfg.out_dir
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "train.log"
    log(f"config {asdict(cfg)}", log_path)

    train_loader, val_loader = _loader(cfg, "train"), _loader(cfg, "val")
    log(f"windows train={len(train_loader.dataset)} val={len(val_loader.dataset)}", log_path)
    model = ConditionalUNet().to(cfg.device)
    log(f"parameters={count_parameters(model)}", log_path)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs)
    best, start = float("inf"), 0
    if resume:
        ckpt = torch.load(resume, map_location=cfg.device, weights_only=False)
        model.load_state_dict(ckpt["model"]); opt.load_state_dict(ckpt["opt"])
        start = int(ckpt["epoch"])
        log(f"resumed {resume} at epoch {start}", log_path)

    best_path = out / "best.pt"
    for offset in range(1, cfg.epochs + 1):
        epoch = start + offset
        model.train()
        t0, running, seen = time.perf_counter(), 0.0, 0
        for step, batch in enumerate(train_loader, 1):
            loss = _step(model, batch, cfg)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            running += loss.item(); seen += 1
            if step % cfg.log_every == 0:
                log(f"ep{epoch} step{step} loss={running/seen:.4f} {(time.perf_counter()-t0)/seen:.3f}s/step", log_path)
            if cfg.max_steps and step >= cfg.max_steps:
                break
        sched.step()
        val = _validate(model, val_loader, cfg)
        log(f"ep{epoch} val={val:.4f}", log_path)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "cfg": asdict(cfg), "epoch": epoch, "best": best, "val": val}, out / "last.pt")
        if val < best:
            best = val
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "epoch": epoch, "val": best}, best_path)
            log(f"saved best val={best:.4f} -> {best_path}", log_path)
    (out / "summary.json").write_text(json.dumps(
        {"best": best, "last_epoch": cfg.epochs, "config": asdict(cfg)}, indent=2, default=str), encoding="utf-8")
    return best_path
