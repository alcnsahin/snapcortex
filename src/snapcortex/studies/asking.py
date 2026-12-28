"""Asking a brain exam questions so that no answer can depend on another question.

Weights are frozen and the only memory is the question's own notes. Questions are shuffled, two
versions of one task never share a batch, and nothing tells the brain that a twin exists. A sample
of the questions is asked again one at a time to confirm that batching changes nothing.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Hashable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .. import _seeds
from ..coder import AbstainingCoder
from ..gate import answer
from ..library import Task

BATCH = 64


def deal(groups: Sequence[Hashable], seed: str) -> list[list[int]]:
    """Shuffle positions into batches of 64 that hold at most one member of each group."""
    waiting = list(range(len(groups)))
    random.Random(seed).shuffle(waiting)
    out: list[list[int]] = []
    late: list[int] = []
    while waiting or late:
        used: set[Hashable] = set()
        batch: list[int] = []
        rest: list[int] = []
        for i in late + waiting:
            if len(batch) == BATCH:
                break
            if groups[i] in used:
                rest.append(i)
            else:
                used.add(groups[i])
                batch.append(i)
        waiting, late = (late + waiting)[len(batch) + len(rest) :], rest
        out.append(batch)
    return out


def fingerprint(model: torch.nn.Module) -> str:
    """Digest of all weights; equal before and after an exam if nothing was learned."""
    data = b"".join(v.contiguous().numpy().tobytes() for v in model.state_dict().values())
    return hashlib.sha256(data).hexdigest()


def file_digest(path: str | Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


Job = tuple[Hashable, Tensor, Task]
"""(group of twins, contents of the notes, task)."""


def ask(
    coder: AbstainingCoder, jobs: Sequence[Job], seed: str = "III-A-1.0", alone: int = 100
) -> tuple[list[tuple[str, float]], dict[str, Any]]:
    """Answers in the order of ``jobs``, and the checks on their independence."""
    out: list[tuple[str, float]] = [("", 0.0)] * len(jobs)
    batches = deal([g for g, _, _ in jobs], seed)
    for batch in batches:
        got = answer(coder, [jobs[i][1] for i in batch], [jobs[i][2] for i in batch])
        for i, x in zip(batch, got, strict=True):
            out[i] = x
    picked = random.Random(_seeds.ALONE).sample(range(len(jobs)), min(alone, len(jobs)))
    same = 0
    for i in picked:
        code, lacking = answer(coder, [jobs[i][1]], [jobs[i][2]])[0]
        same += code == out[i][0] and (lacking > 0.5) == (out[i][1] > 0.5)
    twins = sum(len(b) != len({jobs[i][0] for i in b}) for b in batches)
    return out, {"same when alone": f"{same}/{len(picked)}", "batches with twins": twins}
