"""Study III-C, protocol III-1.0: training one arm with one seed.

The arms differ only in the mixture of example kinds (:data:`snapcortex.conflicts.ARMS`). With the
same seed, all arms see the same tasks in the same order. Examples whose notes are not enough
contribute only to the decision to abstain.

    python -m snapcortex.training.conflict C1 0 c1_0.safetensors --weights weights
"""

from __future__ import annotations

import argparse
import random
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor

from .. import _seeds
from ..brain import Brain
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..conflicts import ARMS, Example, sample
from ..weights import load_abstaining, load_brain, load_codecs, save_weights
from .coder import CoderBatch, make_batch, program_losses, read_notes
from .common import Meter, cosine, quiet_cpu, update

BATCH, LR, WARMUP = 32, 3e-4, 200


def draw_batch(arm: str, seed: int, at: int) -> tuple[int, CoderBatch, list[Example]]:
    """The next batch from example number ``at``: (next number, batch, examples)."""
    drawn: list[Example] = []
    while len(drawn) < BATCH:
        x = sample(f"III-1.0-{seed}-{at}", arm)
        at += 1
        if x is not None:
            drawn.append(x)
    r = random.Random(f"{_seeds.STEP}-{seed}-{at}")
    picked = []
    for i, x in enumerate(drawn):
        steps = len(x.task.program)
        chosen = r.sample(range(steps), min(3, steps))
        picked += [(i, j) for j in chosen if x.answerable]
    batch = make_batch(
        [[n.text for n in x.notes] for x in drawn],
        [x.library for x in drawn],
        [x.task for x in drawn],
        picked,
        [x.answerable for x in drawn],
    )
    return at, batch, drawn


def losses(
    coder: AbstainingCoder, b: CoderBatch, memory: Tensor, keep: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """(spelling out the calls, number of steps, deciding whether the notes are enough)."""
    words, more, lacking = coder.look(memory, keep, b.prompts)
    calls, length = program_losses(coder, b, memory, keep, words, more)
    enough = F.binary_cross_entropy_with_logits(lacking, (~b.answerable).float())
    return calls, length, enough


def train(
    coder: AbstainingCoder, brain: Brain, codecs: Codecs, arm: str, seed: int, steps: int = 3000
) -> Counter[str]:
    """Train ``coder`` in place and return how often each kind was seen."""
    torch.manual_seed(seed)
    coder.train()
    ps = [p for p in coder.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(ps, lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    r, at, seen = random.Random(f"{_seeds.SQUEEZE}-{seed}"), 0, Counter[str]()
    meter = Meter(("calls", "length", "enough"))
    for s in range(1, steps + 1):
        at, b, drawn = draw_batch(arm, seed, at)
        seen.update(x.kind for x in drawn)
        memory, keep = read_notes(brain, codecs, b, r)
        with torch.autocast("cpu", torch.bfloat16):
            ls = losses(coder, b, memory, keep)
        total = ls[0] + 0.3 * ls[1] + 0.3 * ls[2]
        update(optimiser, total, ps, cosine(LR, s, steps, WARMUP))
        meter.add(ls)
        if s % 100 == 0:
            print(f"step {s}  {meter.report()}", flush=True)
    coder.eval()
    return seen


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=list(ARMS))
    p.add_argument("seed", type=int)
    p.add_argument("out")
    p.add_argument("--weights", default="weights", help="folder with the published weights")
    p.add_argument("--steps", type=int, default=3000)
    a = p.parse_args()
    quiet_cpu()
    w = Path(a.weights)
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    coder = load_abstaining(w / "coder.safetensors", brain)
    seen = train(coder, brain, codecs, a.arm, a.seed, a.steps)
    config = {"bits": coder.bits, "arm": a.arm, "seed": a.seed, "steps": a.steps}
    save_weights(coder, a.out, "abstaining", config)
    print(dict(seen))


if __name__ == "__main__":
    main()
