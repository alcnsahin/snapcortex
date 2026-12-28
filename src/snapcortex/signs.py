"""A growing language: when a topic does not fit the brain's alphabet, it derives new signs.

A new sign is a few vectors that the brain sees next to the notes (its meaning) and, if needed, a
new output row it can write with (its spelling). Both travel inside the topic's pack; the brain's
weights never change. We do not say what a sign should mean. The brain adjusts it whenever it gets a
correct example of the topic wrong, then practises on new tasks and keeps the attempts that worked.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .brain import pad, stack_memories
from .coder import SymbolicCoder, prompt_ids
from .library import Library, Task
from .tokenizer import BOS, INDEX, NEWLINE, PAD, encode

Example = tuple[Tensor, Library, Task]
"""(recalled vectors, library, task)."""


class Signs(nn.Module):
    """``n`` meaning vectors and one output row for each token in ``output_ids``."""

    def __init__(self, d: int, n: int = 4, output_ids: Sequence[int] = (INDEX[">>"],)) -> None:
        super().__init__()
        self.vectors = nn.Parameter(torch.randn(n, d) * 0.02)
        self.output_ids = list(output_ids)
        self.outputs = nn.Parameter(torch.zeros(len(self.output_ids), d))

    @torch.no_grad()
    def quantise(self, bits: int) -> Signs:
        """Round in place to the form that travels in a pack."""
        from .compression import quantise

        for p in (self.vectors, self.outputs):
            p.copy_(quantise(p, bits))
        return self


def topic_is_active(recalled: Sequence[int], sizes: Sequence[int], k: int) -> bool:
    """Whether most recalled notes come from the ``k``-th plugged pack (``sizes``: notes per pack).

    Signs should only be given when their own topic is in play; otherwise they disturb the others.
    """
    start = sum(sizes[:k])
    return 2 * sum(start <= i < start + sizes[k] for i in recalled) > len(recalled)


class SignedCoder:
    """Runs an unchanged coder with extra signs plugged in; same interface as the coder."""

    def __init__(self, coder: SymbolicCoder, signs: Sequence[Signs]) -> None:
        self.coder, self.signs = coder, list(signs)

    def _with_signs(self, memories: Sequence[Tensor | None]) -> list[Tensor | None]:
        extra = [s.vectors.detach() for s in self.signs]
        out: list[Tensor | None] = []
        for m in memories:
            parts = extra + ([m] if m is not None else [])
            out.append(torch.cat(parts) if parts else None)
        return out

    @contextmanager
    def _new_spellings(self) -> Iterator[None]:
        table = self.coder.brain.embedding.weight
        old = table.data.clone()
        for s in self.signs:
            table.data[s.output_ids] = old[s.output_ids] + s.outputs.detach()
        try:
            yield
        finally:
            table.data.copy_(old)

    def write(
        self, memories: Sequence[Tensor | None], prompts: Sequence[list[int]]
    ) -> list[Tensor]:
        """One program per task, written with the signs in view."""
        return self.coder.write(self._with_signs(memories), prompts)

    def run(self, memories: Sequence[Tensor | None], programs: Sequence[Tensor]) -> list[str]:
        """Programs -> runnable code, spelled with the new output rows."""
        with self._new_spellings():
            return self.coder.run(self._with_signs(memories), programs)

    def solve(self, memories: Sequence[Tensor | None], tasks: Sequence[Task]) -> list[str]:
        """Code for each task, given the notes recalled for it."""
        return self.run(memories, self.write(memories, [prompt_ids(t) for t in tasks]))


def _loss(
    coder: SymbolicCoder, signs: Signs, rows: Sequence[Example], rng: random.Random
) -> Tensor:
    """The brain is frozen; the gradient reaches only the signs."""
    n = len(signs.vectors)
    blank = torch.zeros_like(signs.vectors)
    padded, keep = stack_memories([torch.cat((blank, m)) for m, *_ in rows], coder.d)
    filled = []
    for i, (m, *_) in enumerate(rows):  # signs stand right before the notes of every row
        at = padded.size(1) - len(m) - n
        filled.append(torch.cat((padded[i, :at], signs.vectors, padded[i, at + n :])))
    memory = torch.stack(filled)
    words, more = coder.plan(memory, keep, pad([prompt_ids(t) for *_, t in rows]))
    steps = [len(t.program) for *_, t in rows]
    pick = [(i, j) for i, s in enumerate(steps) for j in rng.sample(range(s), min(2, s))]
    ids = pad([[BOS, *encode(rows[i][1].code([rows[i][2].program[j]])), NEWLINE] for i, j in pick])
    a, b = torch.tensor(pick).T
    table = coder.brain.embedding.weight.index_add(0, torch.tensor(signs.output_ids), signs.outputs)
    meaning = coder.meaning(words[a, b]).to(memory.dtype)
    x = torch.cat((memory[a], meaning, table[ids[:, :-1]]), 1)
    on = torch.cat((keep[a], torch.ones(len(a), 4, dtype=torch.bool), ids[:, :-1] != PAD), 1)
    scores = coder.run_decoder(x, on)[:, -(ids.size(1) - 1) :] @ table.T
    y = ids[:, 1:]
    exists = (torch.arange(more.size(1))[None] < torch.tensor(steps)[:, None]).float()
    spelling = F.cross_entropy(scores.float()[y != PAD], y[y != PAD])
    return spelling + 0.3 * F.binary_cross_entropy_with_logits(more, exists)


def learn_signs(
    coder: SymbolicCoder,
    examples: Sequence[Example],
    steps: int = 300,
    n: int = 4,
    seed: int = 0,
    lr: float = 0.02,
    signs: Signs | None = None,
    batch: int = 16,
) -> Signs:
    """Derive new signs from correct examples of a topic. ``coder`` is not changed."""
    torch.manual_seed(seed)
    rng = random.Random(seed)
    signs = signs or Signs(coder.d, n)
    frozen = {p: p.requires_grad for p in coder.parameters()}
    for p in frozen:
        p.requires_grad_(False)
    optimiser = torch.optim.Adam(signs.parameters(), lr=lr)
    try:
        with torch.enable_grad():
            for s in range(steps):
                for g in optimiser.param_groups:
                    g["lr"] = lr * min(1, (s + 1) / 20) * (1 - 0.9 * s / steps)
                rows = rng.choices(examples, k=min(batch, len(examples)))
                loss = _loss(coder, signs, rows, rng)
                optimiser.zero_grad()
                loss.backward()  # type: ignore[no-untyped-call]
                optimiser.step()
    finally:
        for p, was in frozen.items():
            p.requires_grad_(was)
    return signs


def practise(
    coder: SymbolicCoder,
    signs: Signs,
    tasks: Sequence[Example],
    examples: Sequence[Example],
    steps: int = 150,
    seed: int = 0,
) -> tuple[Signs, int]:
    """Try ``tasks`` alone, keep the attempts that ran correctly, and refine the signs with them.

    Returns the signs and the number of attempts that worked.
    """
    from .library import execute

    codes = SignedCoder(coder, [signs]).solve([m for m, *_ in tasks], [t for *_, t in tasks])
    won = [x for x, c in zip(tasks, codes, strict=True) if execute(x[1], x[2], c).passed]
    return learn_signs(coder, [*examples, *won], steps, seed=seed, signs=signs, lr=0.01), len(won)
