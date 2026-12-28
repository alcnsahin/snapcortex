"""Training the symbolic coder: a brain that writes programs in words of its own.

    python -m snapcortex.training.coder weights/brain.safetensors my-coder.safetensors \\
        --linear weights/codec-linear.safetensors --short weights/codec-short.safetensors
"""

from __future__ import annotations

import argparse
import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from ..brain import Brain, pad, stack_memories
from ..codec import Codecs
from ..coder import LONGEST, SymbolicCoder, prompt_ids, trainable_copy
from ..library import Library, Task, make_library, make_task
from ..notes import FORMATS, function_note, project_note, rule_note
from ..tokenizer import BOS, NEWLINE, PAD, encode
from ..weights import load_brain, load_codecs, save_weights
from .common import Meter, cosine, quiet_cpu, update


@dataclass
class CoderBatch:
    """Notes of all examples in one tensor, and the calls some steps should become."""

    notes: Tensor
    counts: list[int]
    """Notes per example."""
    is_rule: Tensor
    prompts: Tensor
    lengths: Tensor
    """Steps per example."""
    picked: Tensor
    """(example, step) pairs whose call is spelled out."""
    calls: Tensor
    answerable: Tensor
    """Examples whose notes are enough; all of them unless conflicts are trained."""


def make_batch(
    notes: Sequence[Sequence[str]],
    libraries: Sequence[Library],
    tasks: Sequence[Task],
    picked: Sequence[tuple[int, int]],
    answerable: Sequence[bool] | None = None,
) -> CoderBatch:
    """Texts -> tensors."""
    calls = [[BOS, *encode(libraries[i].code([tasks[i].program[j]])), NEWLINE] for i, j in picked]
    return CoderBatch(
        pad([encode(n) for ns in notes for n in ns]),
        [len(ns) for ns in notes],
        torch.tensor([n.startswith("library ") for ns in notes for n in ns]),
        pad([prompt_ids(t) for t in tasks]),
        torch.tensor([len(t.program) for t in tasks]),
        torch.tensor(picked),
        pad(calls),
        torch.tensor(answerable or [True] * len(tasks)),
    )


class LongTasks(IterableDataset[CoderBatch]):
    """Tasks of 1 to 8 steps with 6 to 14 notes; the longest length grows during ``ramp``."""

    def __init__(self, batch: int, seed: int, ramp: int = 1) -> None:
        self.batch, self.seed, self.ramp = batch, seed, ramp

    @staticmethod
    def example(r: random.Random, longest: int = LONGEST) -> tuple[list[str], Task, Library]:
        """(notes, task, library)."""
        library, other = make_library(r, size=12), make_library(r, size=10)
        lengths = [x for x in (1, 2, 3, 3, 4, 5, 6, 7, 8) if x <= longest]
        task = make_task(r, library, r.choice(lengths))
        need = [k for k, _ in task.program]

        def fmt() -> str:
            return "signature" if r.random() < 0.7 else r.choice(FORMATS)

        notes = [rule_note(library)] + [function_note(library, k, fmt(), r) for k in need]
        if r.random() < 0.6:
            notes.append(project_note(make_library(r, size=2).name, library))
        rest = [k for k in library.functions if k not in need]
        while len(notes) < r.randint(6, 14):
            if rest and r.random() < 0.7:
                notes.append(function_note(library, rest.pop(), fmt(), r))
            else:
                k = r.choice(sorted(other.functions))
                if k not in need:
                    notes.append(function_note(other, k, fmt(), r))
        r.shuffle(notes)
        return notes, task, library

    def __iter__(self) -> Iterator[CoderBatch]:
        worker = get_worker_info()
        r = random.Random(self.seed * 1000 + (worker.id if worker else 0))
        n = 0
        while True:
            n += 1
            longest = 1 + int((LONGEST - 1) * min(1, n / self.ramp))
            drawn = [self.example(r, longest) for _ in range(self.batch)]
            picked = [
                (i, j)
                for i, (_, t, _) in enumerate(drawn)
                for j in r.sample(range(len(t.program)), min(3, len(t.program)))
            ]
            notes, tasks, libraries = zip(*drawn, strict=True)
            yield make_batch(notes, libraries, tasks, picked)


@torch.no_grad()
def read_notes(
    brain: Brain, codecs: Codecs | None, b: CoderBatch, r: random.Random
) -> tuple[Tensor, Tensor]:
    """What the coder reads: note vectors, often compressed the way packs store them."""
    content = brain.write(b.notes)[0]
    if codecs is not None and r.random() < 0.6:
        got = codecs["linear"].round_trip(content, r.choice((192, 256, 384)))
        if r.random() < 0.6:
            functions = ~b.is_rule
            bits = r.choice((32, 40, 48, 64))
            got[functions] = codecs["short"].round_trip(content[functions], bits)
        content = got
    parts = [m.reshape(-1, brain.d) for m in torch.split(content, b.counts)]
    return stack_memories(parts, brain.d)


def program_losses(
    coder: SymbolicCoder, b: CoderBatch, memory: Tensor, keep: Tensor, words: Tensor, more: Tensor
) -> tuple[Tensor, Tensor]:
    """(spelling out the calls, knowing how many steps there are)."""
    i, j = b.picked.T
    scores = coder.call_scores(memory[i], keep[i], words[i, j], b.calls[:, :-1])
    y, ok = b.calls[:, 1:], b.answerable
    exists = (torch.arange(more.size(1))[None] < b.lengths[:, None]).float()
    return (
        F.cross_entropy(scores.float()[y != PAD], y[y != PAD]),
        F.binary_cross_entropy_with_logits(more[ok], exists[ok]),
    )


def train(
    brain: Brain,
    codecs: Codecs | None,
    steps: int = 6000,
    ramp: int = 1500,
    batch: int = 32,
    bits: int = 16,
    lr: float = 6e-4,
    seed: int = 31,
    workers: int = 1,
) -> SymbolicCoder:
    """Train a coder on top of ``brain``, whose note writer stays as it is."""
    torch.manual_seed(0)
    coder = SymbolicCoder(trainable_copy(brain), bits).train()
    ps = [p for p in coder.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(ps, lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    data = iter(DataLoader(LongTasks(batch, seed, ramp), batch_size=None, num_workers=workers))
    r, meter = random.Random(0), Meter(("calls", "length"))
    for s in range(1, steps + 1):
        b = next(data)
        coder.hardness = min(1.0, s / ramp)
        memory, keep = read_notes(brain, codecs, b, r)
        with torch.autocast("cpu", torch.bfloat16):
            words, more = coder.plan(memory, keep, b.prompts)
            ls = program_losses(coder, b, memory, keep, words, more)
        update(optimiser, ls[0] + 0.3 * ls[1], ps, cosine(lr, s, steps, 200))
        meter.add(ls)
        if s % 100 == 0:
            print(f"step {s}  {meter.report()}", flush=True)
    return coder.eval()


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brain")
    p.add_argument("out")
    p.add_argument("--linear", required=True)
    p.add_argument("--short", required=True)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--ramp", type=int, default=1500)
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    quiet_cpu()
    codecs = load_codecs(a.linear, a.short)
    coder = train(load_brain(a.brain), codecs, a.steps, a.ramp, a.batch)
    save_weights(coder, a.out, "coder", {"bits": coder.bits})


if __name__ == "__main__":
    main()
