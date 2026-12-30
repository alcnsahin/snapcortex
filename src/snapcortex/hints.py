"""Learned hints: a few numbers plugged into a gate that itself does not change (Study III-B).

A hint is 64 numbers, added to what the gate holds internally about every rule note. They are the
same in every question, so a hint can carry neither the answer to a question nor its sources, and
it sits on *all* rule notes, contested or not; otherwise its mere presence would give a conflict
away.

The gate's 128 internal directions are split at random into two halves. The first *writing* of a
hint uses one half, the second writing the other. The same lesson can thus be written twice without
the two having a direction in common.

Plugging leaves no trace. Without the hint, the gate decides exactly as before.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Final

import torch
from torch import Tensor

from . import _seeds
from .gate import Decision, Gate, Question, read_decisions
from .transfer import transfer_inputs

WIDTH: Final = 128
"""Internal width of the gate."""
SIZE: Final = 64
"""Numbers in a hint. The gate has 777,834."""


def directions(seed: int) -> tuple[Tensor, Tensor]:
    """The 64 directions of the first writing and the 64 of the second, all at right angles."""
    digest = hashlib.sha256(_seeds.hint_directions(seed).encode()).hexdigest()
    g = torch.Generator().manual_seed(int(digest[:12], 16))
    q = torch.linalg.qr(torch.randn(WIDTH, WIDTH, generator=g, dtype=torch.float64))[0]
    return q[:, :SIZE].float(), q[:, SIZE:].float()


def rule_notes(questions: Sequence[Question], width: int) -> Tensor:
    """1 for every rule note, else 0. Whether there is a conflict plays no part."""
    out = torch.zeros(len(questions), width)
    for i, q in enumerate(questions):
        for j, n in enumerate(q.notes):
            out[i, j] = n.key == "rule"
    return out


@contextmanager
def plugged(gate: Gate, at: Tensor, vector: Tensor | None) -> Iterator[None]:
    """Add ``vector`` (128 numbers) to the notes marked in ``at``. ``None`` touches nothing."""
    if vector is None:
        yield
        return
    hint = at[..., None] * vector.expand(len(at), -1)[:, None]
    hook = gate.note.register_forward_hook(lambda _module, _inputs, out: out + hint)
    try:
        yield
    finally:
        hook.remove()


@torch.no_grad()
def decide_with_hint(
    gate: Gate,
    questions: Sequence[Question],
    contents: Sequence[Tensor],
    steps: Sequence[Tensor],
    vector: Tensor | None = None,
) -> list[Decision]:
    """Like :func:`snapcortex.transfer.decide_transfer`, with a hint plugged in."""
    out: list[Decision] = []
    for i in range(0, len(questions), 256):
        part = slice(i, i + 256)
        b = transfer_inputs(questions[part], contents[part], steps[part])
        with plugged(gate, rule_notes(questions[part], b["note"].size(1)), vector):
            pick, lacking = gate(b)
        out += read_decisions(pick, lacking, steps[part], b["step"].size(1))
    return out


def gate_digest(gate: Gate) -> str:
    """Digest of a gate's numbers, to show that a hint left them alone."""
    h = hashlib.sha256()
    for name, x in gate.state_dict().items():
        h.update(name.encode() + x.numpy().tobytes())
    return h.hexdigest()
