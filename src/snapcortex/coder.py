"""Writing programs in symbols of the brain's own instead of in text we could read.

* **Writing**: the task and the recalled notes become one 16-bit *word* per step. Nobody says what
  a word means; the only measure is that the program does the right thing when it is run.
* **Running**: the same brain reads a word together with the recalled notes and turns it into the
  real call of that library. A word means nothing by itself; the notes give it its meaning.

Both roles share the brain's weights. The part that writes notes is frozen, so networks and packs
written earlier stay readable.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Callable, Iterable, Sequence
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .brain import Brain, pad, stack_memories
from .library import Task, cues, prompt
from .network import AssociativeNetwork, FloatArray
from .tokenizer import BOS, NEWLINE, PAD, decode, encode

LONGEST = 8
"""The longest program, in steps."""

Word = Tensor
"""The bits of one step."""


def prompt_ids(task: Task) -> list[int]:
    """The task as the brain reads it."""
    return [BOS, *encode(prompt(task))]


def nest(calls: Iterable[str]) -> str:
    """Apply single-step expressions in order: each one's ``x`` is the result of the previous."""
    code = "x"
    for call in calls:
        inner = code
        code = re.sub(r"\bx\b", lambda _, inner=inner: inner, call)  # type: ignore[misc]
    return code


def trainable_copy(brain: Brain) -> Brain:
    """A copy in which only the thinking part can learn; the note writer stays frozen."""
    b = copy.deepcopy(brain)
    for p in b.parameters():
        p.requires_grad_(False)
    for m in (b.decoder, b.norm):
        for p in m.parameters():
            p.requires_grad_(True)
    return b


class SymbolicCoder(nn.Module):
    """A brain that writes one short binary word per step."""

    def __init__(self, brain: Brain, bits: int = 16) -> None:
        super().__init__()
        self.brain, self.bits = brain, bits
        d, spread = brain.d, brain.embedding.weight.std()
        self.steps = nn.Parameter(torch.randn(LONGEST + 1, d) * spread)
        self.to_bits, self.from_bits = nn.Linear(d, bits), nn.Linear(bits, 4 * d)
        self.has_step = nn.Linear(d, 1)
        self.word_role = nn.Parameter(torch.randn(4, d) * spread)
        self.hardness = 1.0
        """Training only: words start soft and settle on 0/1 as this rises to 1."""

    @property
    def d(self) -> int:
        """Width of the brain's vectors."""
        return self.brain.d

    def run_decoder(self, x: Tensor, keep: Tensor) -> Tensor:
        """The brain's thinking layers over a mixed sequence of vectors."""
        for block in self.brain.decoder:
            x, _ = block(x, mask=keep[:, None, None], causal=True)
        return self.brain.norm(x)

    def states(self, memory: Tensor, keep: Tensor, task: Tensor) -> Tensor:
        """Inner state at every step position after reading notes and task: (B, LONGEST + 1, d)."""
        batch, n = len(task), len(self.steps)
        x = torch.cat((memory, self.brain.embedding(task)), 1)
        on = torch.cat((keep, task != PAD), 1)
        # Gaps go to the front, so that distances do not depend on the rest of the batch.
        order = on.int().argsort(dim=1, stable=True)
        x, on = x.gather(1, order[..., None].expand_as(x)), on.gather(1, order)
        x = torch.cat((x, self.steps.expand(batch, -1, -1)), 1)
        on = torch.cat((on, torch.ones(batch, n, dtype=torch.bool)), 1)
        return self.run_decoder(x, on)[:, -n:]

    def words(self, states: Tensor) -> tuple[Tensor, Tensor]:
        """States -> (words of ±1 with a straight-through gradient, "this step exists" scores)."""
        p = torch.tanh(F.layer_norm(self.to_bits(states).float(), (self.bits,)))
        b = torch.where(p > 0, 1.0, -1.0)
        if self.training and self.hardness < 1:
            noisy = p + 0.2 * torch.randn_like(p)
            b = self.hardness * b + (1 - self.hardness) * noisy
        return p + (b - p).detach(), self.has_step(states)[..., 0].float()

    def plan(self, memory: Tensor, keep: Tensor, task: Tensor) -> tuple[Tensor, Tensor]:
        """Words and step scores for every position."""
        return self.words(self.states(memory, keep, task))

    def meaning(self, word: Tensor) -> Tensor:
        """A word as the runner sees it: four vectors, the size of a note."""
        return self.from_bits(word).view(len(word), 4, -1) + self.word_role

    def call_scores(self, memory: Tensor, keep: Tensor, word: Tensor, ids: Tensor) -> Tensor:
        """Teacher-forced scores for spelling out the call that ``word`` stands for."""
        parts = (memory, self.meaning(word).to(memory.dtype), self.brain.embedding(ids))
        on = torch.cat((keep, torch.ones(len(ids), 4, dtype=torch.bool), ids != PAD), 1)
        h = self.run_decoder(torch.cat(parts, 1), on)
        return h[:, -ids.size(1) :] @ self.brain.embedding.weight.T

    @torch.no_grad()
    def write(
        self, memories: Sequence[Tensor | None], prompts: Sequence[list[int]]
    ) -> list[Tensor]:
        """One program per task: a boolean tensor (steps, bits)."""
        out: list[Tensor] = []
        for i in range(0, len(prompts), 64):
            memory, keep = stack_memories(memories[i : i + 64], self.d)
            words, more = self.plan(memory, keep, pad(prompts[i : i + 64]))
            out += _cut(words, more)
        return out

    @torch.no_grad()
    def run(
        self,
        memories: Sequence[Tensor | None],
        programs: Sequence[Tensor],
        max_new: int = 24,
    ) -> list[str]:
        """Programs -> runnable code, one call per word, nested in order."""
        flat = [(i, w) for i, p in enumerate(programs) for w in p]
        words = torch.stack([w for _, w in flat]).float() * 2 - 1
        meanings = self.meaning(words)
        inputs = [
            meaning if (m := memories[i]) is None else torch.cat((m, meaning))
            for (i, _), meaning in zip(flat, meanings, strict=True)
        ]
        spelled = self.brain.generate(inputs, [[BOS]] * len(flat), NEWLINE, max_new)
        calls: list[list[str]] = [[] for _ in programs]
        for (i, _), ids in zip(flat, spelled, strict=True):
            calls[i].append(decode(ids).strip())
        return [nest(c) for c in calls]

    def solve(self, memories: Sequence[Tensor | None], tasks: Sequence[Task]) -> list[str]:
        """Code for each task, given the notes recalled for it."""
        return self.run(memories, self.write(memories, [prompt_ids(t) for t in tasks]))


def _cut(words: Tensor, more: Tensor) -> list[Tensor]:
    """Keep the words up to the first position that says "no such step" (at least one)."""
    n = (more <= 0).int().argmax(1).clamp_min(1)
    return [words[j, : n[j]] > 0 for j in range(len(n))]


class Judgement(NamedTuple):
    """A program together with the coder's own view of it."""

    program: Tensor
    lacking: float
    """Probability that the notes are not enough."""
    firmness: float
    """How far from undecided the least certain word is, between 0 and 1."""


class AbstainingCoder(SymbolicCoder):
    """A coder that can also say "I do not have enough information".

    The decision is one number read from the state of the first step. The program is written either
    way, so one answer can be scored both as if it had to answer and as if it was free to abstain.
    """

    def __init__(self, brain: Brain, bits: int = 16) -> None:
        super().__init__(brain, bits)
        self.lacking = nn.Linear(brain.d, 1)
        nn.init.zeros_(self.lacking.weight)
        nn.init.zeros_(self.lacking.bias)

    def look(self, memory: Tensor, keep: Tensor, task: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """(words, "this step exists", "not enough information") scores."""
        h = self.states(memory, keep, task)
        words, more = self.words(h)
        return words, more, self.lacking(h[:, 0])[..., 0].float()

    @torch.no_grad()
    def first_state(self, memories: Sequence[Tensor | None], tasks: Sequence[Task]) -> Tensor:
        """State of the first step followed by the raw "lacking" score: (tasks, d + 1)."""
        out = []
        for i in range(0, len(tasks), 128):
            memory, keep = stack_memories(memories[i : i + 128], self.d)
            h = self.states(memory, keep, pad([prompt_ids(t) for t in tasks[i : i + 128]]))[:, 0]
            out.append(torch.cat((h, self.lacking(h)), 1).float())
        return torch.cat(out)

    @torch.no_grad()
    def judge(
        self, memories: Sequence[Tensor | None], prompts: Sequence[list[int]]
    ) -> list[Judgement]:
        """Write every program and judge it; tasks in a batch do not see each other."""
        out: list[Judgement] = []
        for i in range(0, len(prompts), 64):
            memory, keep = stack_memories(memories[i : i + 64], self.d)
            h = self.states(memory, keep, pad(prompts[i : i + 64]))
            words, more = self.words(h)
            firm = torch.tanh(F.layer_norm(self.to_bits(h).float(), (self.bits,))).abs().mean(-1)
            lacking = torch.sigmoid(self.lacking(h[:, 0])[..., 0].float())
            for j, program in enumerate(_cut(words, more)):
                least = float(firm[j, : len(program)].min())
                out.append(Judgement(program, float(lacking[j]), least))
        return out


def recall_for_task(
    network: AssociativeNetwork,
    address: Callable[[list[str]], FloatArray],
    project: str,
    text: str,
    k: int = 6,
    size: int = 2,
) -> list[int]:
    """Recall for a task of any length: cues are asked ``size`` at a time and the notes pooled.

    ``address`` turns cue texts into addresses, usually with the brain that wrote the network.
    """
    steps, found = cues(text), []
    for i in range(0, len(steps), size):
        found += network.recall(address([f"project {project}", *steps[i : i + size]]), k)
    return list(dict.fromkeys(found))
