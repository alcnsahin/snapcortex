"""Training the miniature brain.

Every example comes with a brand-new library, so there is nothing to memorise. The brain can only
learn the skill itself: write the note, address it, and use what is recalled.

    python -m snapcortex.training.brain weights/my-brain.safetensors --steps 6000
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterator
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..brain import Brain, pad
from ..coder import prompt_ids
from ..library import OPERATIONS, SYLLABLES, cues, make_library, make_task
from ..notes import FORMATS, function_note, project_note, rule_note
from ..tokenizer import BOS, PAD, SYLLABLE_IDS, VOCABULARY, encode
from ..weights import load_brain, save_weights
from ..worlds import plan_and_code
from .common import Meter, cosine, quiet_cpu, update

FUNCTIONS, NOTES = 8, 7
"""Functions per library and notes recalled per example."""
KINDS = [*sorted(OPERATIONS), "rule", "project"]


class Sample(NamedTuple):
    """One example as token lists."""

    notes: list[list[int]]
    kinds: list[str]
    question: list[int]
    answer: list[int]
    cues: list[tuple[list[int], str]]
    names: list[tuple[list[int], list[int]]]


def draw_sample(rng: random.Random, easy: int = 0) -> Sample:
    """An example; ``easy > 0`` gives a one-step task with only that many notes."""
    library = make_library(rng, size=FUNCTIONS)
    task = make_task(rng, library, 1 if easy else None)
    need = [k for k, _ in task.program]
    rest = [k for k in library.functions if k not in need]
    fixed = rng.choice(FORMATS) if rng.random() < 0.5 else None

    def fmt() -> str:
        return fixed or rng.choice(FORMATS)

    notes = [(function_note(library, k, fmt(), rng), k) for k in need]
    if rng.random() < 0.7:
        notes.append((rule_note(library), "rule"))
    other = make_library(rng, size=FUNCTIONS)
    project = rng.choice(SYLLABLES) + rng.choice(SYLLABLES)
    if not easy and rng.random() < 0.5:
        notes.append((project_note(project, library), "project"))
    while len(notes) < (easy or NOTES):
        if rest and rng.random() < 0.7:
            k = rest.pop()
            notes.append((function_note(library, k, fmt(), rng), k))
        else:
            k = rng.choice(sorted(other.functions))
            if k not in need:
                notes.append((function_note(other, k, fmt(), rng), k))
    rng.shuffle(notes)
    names = [
        (encode(f"project {project}"), encode(project_note(project, library))),
        (encode(f"library {library.name}"), encode(rule_note(library))),
    ]
    return Sample(
        [encode(n) for n, _ in notes],
        [k for _, k in notes],
        prompt_ids(task),
        encode(plan_and_code(library, task)),
        [(encode(s), k) for s, (k, _) in zip(cues(task.text), task.program, strict=True)],
        names,
    )


class Batch(NamedTuple):
    """Tensors of one training step."""

    notes: Tensor
    note_kinds: Tensor
    ids: Tensor
    is_answer: Tensor
    cues: Tensor
    cue_kinds: Tensor
    names: Tensor
    named_notes: Tensor


class Stream(IterableDataset[Batch]):
    """Endless batches; one-step tasks first, moving to full tasks between ``ramp`` steps."""

    def __init__(self, batch: int, seed: int, ramp: tuple[int, int] = (0, 1)) -> None:
        self.batch, self.seed, self.ramp = batch, seed, ramp

    def __iter__(self) -> Iterator[Batch]:
        worker = get_worker_info()
        rng = random.Random(self.seed * 1000 + (worker.id if worker else 0))
        start, end = self.ramp
        n = 0
        while True:
            n += 1
            stage = min(1.0, max(0.0, (n - start) / (end - start)))
            easy = 0 if rng.random() < stage else rng.randint(2, 4)
            yield collate([draw_sample(rng, easy) for _ in range(self.batch)])


def collate(samples: list[Sample]) -> Batch:
    """Token lists -> tensors."""
    ids = pad([s.question + s.answer for s in samples])
    is_answer = torch.zeros(ids.shape, dtype=torch.bool)
    for i, s in enumerate(samples):
        is_answer[i, len(s.question) : len(s.question) + len(s.answer)] = True
    all_cues = [c for s in samples for c in s.cues]
    return Batch(
        pad([n for s in samples for n in s.notes]),
        torch.tensor([KINDS.index(k) for s in samples for k in s.kinds]),
        ids,
        is_answer,
        pad([c for c, _ in all_cues]),
        torch.tensor([KINDS.index(k) for _, k in all_cues]),
        pad([a for s in samples for a, _ in s.names]),
        pad([b for s in samples for _, b in s.names]),
    )


def losses(brain: Brain, b: Batch) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """(writing code, addressing by meaning, addressing by name, reading notes back)."""
    n = len(b.ids)
    with torch.autocast("cpu", torch.bfloat16):
        content, address = brain.write(b.notes)
        scores = brain.think(content.reshape(n, -1, brain.d), b.ids[:, :-1], b.is_answer[:, 1:])
        by_step = brain.write(b.cues)[1]
        by_name, named = brain.write(b.names)[1], brain.write(b.named_notes)[1]
        r = torch.randperm(len(b.notes))[: 2 * n]
        full = torch.cat((torch.full((len(r), 1), BOS), b.notes[r]), 1)
        back = brain.think(content[r], full[:, :-1], full[:, 1:] != PAD)
    repeat = F.cross_entropy(back.float(), full[:, 1:][full[:, 1:] != PAD])
    code = F.cross_entropy(scores.float(), b.ids[:, 1:][b.is_answer[:, 1:]])
    s = brain.scale.exp()
    lp = F.log_softmax(s * by_step @ address.T, -1)
    match = b.cue_kinds[:, None] == b.note_kinds[None]
    meaning = -(torch.where(match, lp, -torch.inf).logsumexp(-1)).mean()
    name = F.cross_entropy(s * by_name @ named.T, torch.arange(len(by_name)))
    return code, meaning, name, repeat


def spelling_loss(brain: Brain, rng: random.Random, longest: int, n: int = 128) -> Tensor:
    """Warm-up: write a short name into vectors and read it back. Without it nothing else forms."""
    k = rng.randint(2, longest)
    ids = torch.tensor([[rng.choice(SYLLABLE_IDS) for _ in range(k)] for _ in range(n)])
    full = torch.cat((torch.full((n, 1), BOS), ids), 1)
    with torch.autocast("cpu", torch.bfloat16):
        out = brain.think(brain.write(ids)[0], full[:, :-1])
    return F.cross_entropy(out.float().reshape(-1, out.size(-1)), full[:, 1:].reshape(-1))


def train(
    steps: int = 6000,
    batch: int = 48,
    lr: float = 1e-3,
    d: int = 128,
    seed: int = 0,
    resume: str | None = None,
    warmup: int = 500,
    workers: int = 1,
) -> Brain:
    """Train a brain from scratch, or continue ``resume`` without warm-up and curriculum."""
    torch.manual_seed(seed)
    brain = load_brain(resume).train() if resume else Brain(len(VOCABULARY), d)
    ps = list(brain.parameters())
    optimiser = torch.optim.AdamW(ps, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    stream = Stream(batch, seed + (99 if resume else 1), (-1, 0) if resume else (200, 1500))
    data = iter(DataLoader(stream, batch_size=None, num_workers=workers))
    rng = random.Random(seed)
    for s in range(1, 1 if resume else warmup + 1):
        loss = spelling_loss(brain, rng, 2 if s < warmup / 2 else 6)
        update(optimiser, loss, ps, 1e-3 * min(1, s / 100))
    meter = Meter(("code", "meaning", "name", "repeat"))
    for s in range(1, steps + 1):
        ls = losses(brain, next(data))
        extra = spelling_loss(brain, rng, 4, 32) if not resume and s < 2000 else torch.zeros(())
        total = extra + ls[0] + 0.3 * ls[1] + 0.3 * ls[2] + 0.5 * ls[3]
        update(optimiser, total, ps, cosine(lr, s, steps, 200, 0.05))
        meter.add(ls)
        if s % 100 == 0:
            print(f"step {s}  {meter.report()}", flush=True)
    return brain.eval()


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=48)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--resume")
    a = p.parse_args()
    quiet_cpu(a.threads)
    brain = train(a.steps, a.batch, a.lr, a.d, a.seed, a.resume)
    save_weights(brain, a.out, "brain", dict(brain.config))


if __name__ == "__main__":
    main()
