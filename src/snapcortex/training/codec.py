"""Training an alphabet for a finished brain, on libraries that no exam uses.

First the codec learns to restore note vectors, which is fast because the brain does not run. Then
the measure becomes what matters: can the brain solve the task and repeat the note?

    python -m snapcortex.training.codec weights/brain.safetensors my-codec.safetensors --linear
"""

from __future__ import annotations

import argparse
import random
import time
from collections.abc import Iterable

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.data import DataLoader

from ..brain import Brain, pad
from ..codec import Codec
from ..library import make_library
from ..notes import function_note, project_note, rule_note
from ..tokenizer import BOS, PAD, encode
from ..weights import load_brain, load_codec, save_weights
from .brain import KINDS, Batch, Stream
from .common import Meter, cosine, quiet_cpu, update


@torch.no_grad()
def note_vectors(brain: Brain, n: int, seed: int = 77) -> tuple[Tensor, Tensor]:
    """About ``n`` notes of training libraries: (contents, addresses)."""
    r = random.Random(seed)
    texts: list[str] = []
    while len(texts) < n:
        library = make_library(r, "train", r.randint(6, 14))
        texts += [rule_note(library), project_note(make_library(r, "train", 2).name, library)]
        texts += [function_note(library, k, "signature", r) for k in library.functions]
        # A rule note holds three different names; new names need many more examples of it.
        texts += [rule_note(make_library(r, "train", 2)) for _ in range(6)]
    content, address = [], []
    for i in range(0, n, 512):
        m, a = brain.write(pad([encode(x) for x in texts[i : i + 512]]))
        content.append(m.half())
        address.append(a.half())
    return torch.cat(content), torch.cat(address)


def restore(codec: Codec, brain: Brain, minutes: float, n: int, fresh: bool = True) -> None:
    """Stage 1: learn to restore vectors and addresses at random code lengths."""
    content, address = note_vectors(brain, n)
    flat = content.flatten(1)
    if fresh:
        codec.mean.copy_(flat[:40_000].float().mean(0))
        codec.std.copy_(flat[:40_000].float().std(0))
    ps = list(codec.parameters())
    optimiser = torch.optim.AdamW(ps, lr=1e-3, weight_decay=0.0)
    start, s = time.monotonic(), 0
    while (done := (time.monotonic() - start) / 60 / minutes) < 1:
        s += 1
        i = torch.randint(len(flat), (512,))
        x = flat[i].float()
        y, a = codec.decode_normalised(codec.encode(x, random.choice(codec.sizes), True))
        loss = F.mse_loss(y, (x - codec.mean) / codec.std)
        loss = loss + 0.5 * (1 - (a * address[i].float()).sum(-1)).mean()
        update(optimiser, loss, ps, min(1, s / 100) * cosine(1e-3, 1, 1 / max(done, 1e-9), 1))


def losses(codec: Codec, brain: Brain, b: Batch, m: int) -> tuple[Tensor, ...]:
    """Stage 2: (writing code, reading notes back, address, distance to the original)."""
    n = len(b.ids)
    with torch.no_grad():
        content, address = brain.write(b.notes)
    with torch.autocast("cpu", torch.bfloat16):
        got, a = codec.decode(codec.encode(content, m, True))
        scores = brain.think(got.reshape(n, -1, brain.d), b.ids[:, :-1], b.is_answer[:, 1:])
        rules = (b.note_kinds == KINDS.index("rule")).nonzero()[:, 0]
        r = torch.cat((rules, torch.randperm(len(b.notes))))[: 3 * n]
        full = torch.cat((torch.full((len(r), 1), BOS), b.notes[r]), 1)
        back = brain.think(got[r], full[:, :-1], full[:, 1:] != PAD)
    error = (got.float() - content).flatten(1) / codec.std
    return (
        F.cross_entropy(scores.float(), b.ids[:, 1:][b.is_answer[:, 1:]]),
        F.cross_entropy(back.float(), full[:, 1:][full[:, 1:] != PAD]),
        (1 - (a * address).sum(-1)).mean(),
        error.pow(2).mean(),
    )


def tune(codec: Codec, brain: Brain, data: Iterable[Batch], steps: int) -> None:
    """Stage 2 of the training."""
    ps = list(codec.parameters())
    optimiser = torch.optim.AdamW(ps, lr=3e-4, betas=(0.9, 0.98), weight_decay=0.0)
    meter = Meter(("code", "repeat", "address", "distance"))
    for s, b in zip(range(1, steps + 1), data, strict=False):
        ls = losses(codec, brain, b, random.choice(codec.sizes))
        update(optimiser, torch.stack(ls).sum(), ps, cosine(3e-4, s, steps, 100))
        meter.add(ls)
        if s % 200 == 0:
            print(f"step {s}  {meter.report()}", flush=True)


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("brain")
    p.add_argument("out")
    p.add_argument("--linear", action="store_true", help="train the linear alphabet")
    p.add_argument("--minutes", type=float, default=15, help="length of stage 1")
    p.add_argument("--steps", type=int, default=2000, help="length of stage 2")
    p.add_argument("--notes", type=int, default=240_000)
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--resume")
    a = p.parse_args()
    quiet_cpu(a.threads)
    torch.manual_seed(0)
    random.seed(0)
    brain = load_brain(a.brain).requires_grad_(False)
    c = brain.config
    size = {"bits": 384, "hidden": 0} if a.linear else {}
    codec = load_codec(a.resume) if a.resume else Codec(c["d"], c["slots"], c["address"], **size)
    codec.train()
    if a.minutes > 0:
        restore(codec, brain, a.minutes, a.notes, fresh=not a.resume)
    data = DataLoader(Stream(24, a.seed, (-1, 0)), batch_size=None, num_workers=1)
    tune(codec, brain, data, a.steps)
    save_weights(codec, a.out, "codec", dict(codec.config))


if __name__ == "__main__":
    main()
