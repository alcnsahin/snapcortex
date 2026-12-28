"""Study I, combined exam: do the 24 packs work in a separate session, and for how long a program?

Every pack is read back from its file. The brain and the alphabets are the same for all packs and
nothing is trained.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence
from pathlib import Path

import torch
from torch import Tensor

from ..brain import Brain
from ..codec import Codecs
from ..coder import SymbolicCoder, recall_for_task
from ..library import Task, make_task
from ..packs import Pack, load_pack, plug
from ..worlds import World, passes, solve_in_text
from .natural import rebuild_world, topic_packs

STEPS, PER_LENGTH = (1, 2, 3, 4, 5, 6, 8), 25
CONDITIONS = ("pack", "correct notes", "six packs", "wrong pack", "no notes")
Solver = Callable[[Sequence[Tensor | None], Sequence[Task]], list[str]]


def symbolic(coder: SymbolicCoder) -> Solver:
    """The brain that writes programs in its own words."""
    return coder.solve


def textual(brain: Brain) -> Solver:
    """A brain that writes ordinary code."""

    def solve(memories: Sequence[Tensor | None], tasks: Sequence[Task]) -> list[str]:
        budget = 20 + 24 * max(len(t.program) for t in tasks)
        return solve_in_text(brain, memories, tasks, budget)

    return solve


def pack_questions(world: World, seed: int) -> dict[int, list[tuple[str, int, Task]]]:
    """25 tasks for each program length."""
    r = random.Random(seed)
    out: dict[int, list[tuple[str, int, Task]]] = {}
    for n in STEPS:
        chosen = (r.choice(world.projects) for _ in range(PER_LENGTH))
        out[n] = [(p, li, make_task(r, world.libraries[li], n)) for p, li in chosen]
    return out


@torch.no_grad()
def take_exam(
    brain: Brain,
    codecs: Codecs,
    folder: str | Path,
    seed: int,
    solver: Solver,
    conditions: Sequence[str] = CONDITIONS,
    steps: Sequence[int] = STEPS,
) -> dict[str, dict[int, list[float]]]:
    """Success in percent, per condition and program length, for each of a seed's six packs."""
    packs = [
        load_pack(f, codecs) for f in topic_packs(folder) if f.stem.startswith(f"topic-{seed}")
    ]
    worlds = [rebuild_world(brain, p) for p in packs]
    exams = [
        pack_questions(w, 77 + (p.header.world or {})["seed"])
        for w, p in zip(worlds, packs, strict=True)
    ]
    out: dict[str, dict[int, list[float]]] = {}
    for condition in conditions:
        out[condition] = {}
        for n in steps:
            scores = []
            for i, (world, exam) in enumerate(zip(worlds, exams, strict=True)):
                memories = _memories(condition, packs, i, world, exam[n])
                codes = solver(memories, [t for *_, t in exam[n]])
                worked = [
                    passes(world.libraries[li], t, c)
                    for (_, li, t), c in zip(exam[n], codes, strict=True)
                ]
                scores.append(100 * sum(worked) / len(worked))
            out[condition][n] = scores
    return out


def _memories(
    condition: str,
    packs: Sequence[Pack],
    i: int,
    world: World,
    questions: Sequence[tuple[str, int, Task]],
) -> list[Tensor | None]:
    d = world.content.size(-1)
    if condition == "no notes":
        return [None] * len(questions)
    if condition == "correct notes":
        return [world.content[world.needed(li, t)].reshape(-1, d) for _, li, t in questions]
    if condition == "six packs":
        content, network = plug(packs)
        k = max(p.header.k for p in packs)
    else:
        chosen = packs[(i + 1) % len(packs)] if condition == "wrong pack" else packs[i]
        content, network = chosen.content, chosen.network
        k = packs[i].header.k
    found = [recall_for_task(network, world.address, p, t.text, k) for p, _, t in questions]
    return [content[x].reshape(-1, d) if x else None for x in found]
