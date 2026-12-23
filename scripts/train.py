"""Train the final 4-bar mainline from scratch."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from symfm.config import Config
from symfm.train import run


def main() -> None:
    p = argparse.ArgumentParser(description="从 0 训练 femto_w4 主线 (stem 1x5)")
    p.add_argument("--epochs", type=int, default=Config().epochs)
    p.add_argument("--max-steps", type=int, default=0, help="每轮最多步数，0=全量")
    p.add_argument("--device", default=Config().device)
    p.add_argument("--resume", default=None, help="从 last.pt 断点续训")
    a = p.parse_args()
    run(Config().with_(epochs=a.epochs, max_steps=a.max_steps, device=a.device), resume=a.resume)


if __name__ == "__main__":
    main()
