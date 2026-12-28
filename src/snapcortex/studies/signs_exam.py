"""Study II: do the new signs carried by eight packs work, and what do they cost elsewhere?

Two kinds of topic do not fit the brain's alphabet: ``pipe`` topics use a notation (``x >> f(3)``)
that training never showed, ``combo`` topics a combination of known traits that was held out. The
exam reads the signs back from the pack files.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import torch

from ..brain import Brain
from ..codec import Codecs
from ..coder import SymbolicCoder, recall_for_task
from ..library import Task, make_task
from ..packs import SUFFIX, load_pack
from ..signs import SignedCoder, Signs
from ..worlds import World, build_world, passes
from .answers import percent
from .natural import rebuild_world

Question = tuple[str, int, Task]


def identity(li: int, task: Task) -> tuple[object, ...]:
    """Library and operations of a task, whatever its numbers; exams never repeat a lesson's."""
    return (li, *(k for k, _ in task.program))


def draw_questions(
    world: World,
    r: random.Random,
    n: int,
    held: Collection[tuple[object, ...]] = (),
    lengths: Sequence[int] = (1, 2, 3),
) -> list[Question]:
    """``n`` tasks, none of which is in ``held``."""
    out: list[Question] = []
    while len(out) < n:
        project, li = r.choice(world.projects)
        task = make_task(r, world.libraries[li], r.choice(lengths))
        if identity(li, task) not in held:
            out.append((project, li, task))
    return out


@torch.no_grad()
def score(
    coder: SymbolicCoder,
    signs: Sequence[Signs],
    world: World,
    questions: Sequence[Question],
    recalled: Sequence[torch.Tensor | None] | None = None,
) -> float:
    """Success in percent with the correct notes, or with ``recalled`` ones."""
    memories = recalled or [
        world.content[world.needed(li, t)].reshape(-1, coder.d) for _, li, t in questions
    ]
    codes = SignedCoder(coder, signs).solve(memories, [t for *_, t in questions])
    worked = [
        passes(world.libraries[li], t, c) for (_, li, t), c in zip(questions, codes, strict=True)
    ]
    return percent(np.array(worked)) or 0.0


def take_exam(
    brain: Brain, codecs: Codecs, coder: SymbolicCoder, folder: str | Path, family: str, seed: int
) -> dict[str, float]:
    """All conditions for one pack."""
    pack = load_pack(Path(folder) / f"new-{family}-{seed}{SUFFIX}", codecs)
    assert pack.signs is not None
    signs, world = [pack.signs], rebuild_world(brain, pack)
    r = random.Random(seed)
    questions, long = draw_questions(world, r, 80), draw_questions(world, r, 40, lengths=(5, 6))
    found = [
        pack.memory(recall_for_task(pack.network, world.address, p, t.text, pack.header.k))
        for p, _, t in questions
    ]
    other = build_world(brain, 5, 72_000 + 10 * seed, family)
    elsewhere = draw_questions(other, random.Random(5), 80)
    old = build_world(brain, 5, 70_000 + seed)
    familiar = draw_questions(old, random.Random(1), 80)
    return {
        "correct notes, without signs": score(coder, [], world, questions),
        "correct notes, with signs": score(coder, signs, world, questions),
        "network notes, without signs": score(coder, [], world, questions, found),
        "network notes, with signs": score(coder, signs, world, questions, found),
        "5 to 6 steps, without signs": score(coder, [], world, long),
        "5 to 6 steps, with signs": score(coder, signs, world, long),
        "another topic, without signs": score(coder, [], other, elsewhere),
        "another topic, with signs": score(coder, signs, other, elsewhere),
        "familiar topic, without signs": score(coder, [], old, familiar),
        "familiar topic, signs left on": score(coder, signs, old, familiar),
    }
