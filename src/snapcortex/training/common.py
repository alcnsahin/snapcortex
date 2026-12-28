"""Shared pieces of the training loops."""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import torch
from torch import Tensor


def quiet_cpu(threads: int = 1) -> None:
    """Deterministic, fast CPU settings: denormal numbers slow training down many times over."""
    torch.set_num_threads(threads)
    torch.set_flush_denormal(True)


def cosine(peak: float, step: int, steps: float, warmup: int, floor: float = 0.03) -> float:
    """Learning rate with a linear warm-up and a cosine decay to ``floor`` of the peak."""
    span = (1 - floor) / 2
    return peak * min(1, step / warmup) * (floor + span * (1 + math.cos(math.pi * step / steps)))


def update(
    optimiser: torch.optim.Optimizer, loss: Tensor, parameters: Iterable[Tensor], lr: float
) -> None:
    """One optimiser step with gradient clipping."""
    for g in optimiser.param_groups:
        g["lr"] = lr
    optimiser.zero_grad()
    loss.backward()  # type: ignore[no-untyped-call]
    torch.nn.utils.clip_grad_norm_(parameters, 1.0)
    optimiser.step()


class Meter:
    """Running averages of several losses, printed at intervals."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names, self.total, self.count = list(names), [0.0] * len(names), 0

    def add(self, losses: Iterable[Tensor]) -> None:
        """Record the losses of one step."""
        self.total = [t + float(x.detach()) for t, x in zip(self.total, losses, strict=True)]
        self.count += 1

    def report(self) -> str:
        """The averages since the last report."""
        text = "  ".join(
            f"{n} {t / max(1, self.count):.4f}" for n, t in zip(self.names, self.total, strict=True)
        )
        self.total, self.count = [0.0] * len(self.names), 0
        return text
