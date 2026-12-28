"""Training the gates of III-A-1.0 and III-A-1.1.

With the same seed, all gates see the same questions in the same order and start from the same
weights. The brain is not trained; it only earns the records of the notes.

    python -m snapcortex.training.gate record+links 0 gate.safetensors --coder c1_0.safetensors
    python -m snapcortex.training.gate E3 0 e3.safetensors --coder c1_0.safetensors
"""

from __future__ import annotations

import argparse
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from .. import _seeds
from ..brain import Brain, pad
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..gate import (
    GATES,
    MIX,
    Gate,
    Question,
    Reader,
    attach_records,
    build_topic,
    earn_records,
    gate_inputs,
    gate_loss,
    group,
    solvable,
)
from ..library import cues
from ..sources import ARMS, SEES, hide, hide_at_random, masked_inputs, training_label
from ..tokenizer import encode
from ..weights import load_abstaining, load_brain, load_codecs, save_weights
from .common import Meter, cosine, quiet_cpu, update

STEPS, BATCH, LR, WARMUP = 3000, 64, 5e-4, 200
TOPICS = 120
"""Training topics per seed."""
Deck = list[dict[str, list[int]]]
"""For each task: group -> positions of its questions."""


@torch.no_grad()
def make_questions(
    brain: Brain, codecs: Codecs, coder: AbstainingCoder, seed: int, topics: Sequence[int]
) -> list[Question]:
    """Training questions with earned records. Every seed has topics of its own."""
    reader, out = Reader(brain, codecs), []
    for number in topics:
        topic = build_topic(number + 1000 * seed, "train", steps=(2, 3, 3, 3, 4, 5), extra=True)
        if not topic.questions:
            continue
        records, _ = earn_records(coder, reader, topic, f"train-{seed}")
        attach_records(topic.questions, records)
        flat = [reader.notes(q.notes).reshape(-1, coder.d) for q in topic.questions]
        states = coder.first_state(flat, [q.task for q in topic.questions])
        for q, s in zip(topic.questions, states, strict=True):
            q.state = s
        out += topic.questions
    return out


def make_deck(questions: Sequence[Question], conflicts: Sequence[str]) -> Deck:
    """Sort questions by task and group, leaving out conflicts this gate must not see."""
    by: dict[tuple[object, int], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    for i, q in enumerate(questions):
        what = q.kind.split()[-1]
        if what in ("rule", "function") and what not in conflicts:
            continue
        by[q.topic, q.number][group(q)].append(i)
    return list(by.values())


def draw(r: random.Random, deck: Deck) -> int:
    """A random task, a group from the mixture, and one of its questions."""
    t, g, u = r.randrange(len(deck)), r.choices(list(MIX), list(MIX.values()))[0], r.random()
    pool = deck[t][g]
    return pool[int(u * len(pool))]


def squeeze(raw: Tensor, is_rule: Tensor, codecs: Codecs, r: random.Random) -> Tensor:
    """Notes are sometimes whole and sometimes compressed to varying lengths, as in III-C."""
    if r.random() < 0.3:
        return raw
    got = codecs["linear"].round_trip(raw, r.choice((192, 256, 384)))
    if r.random() < 0.7:
        bits = r.choice((32, 40, 48, 64))
        got[~is_rule] = codecs["short"].round_trip(raw[~is_rule], bits)
    return got


class _Texts:
    """Vectors of every note and step in the training questions, written once."""

    @torch.no_grad()
    def __init__(self, brain: Brain, questions: Sequence[Question]) -> None:
        texts = {n.text: n.key == "rule" for q in questions for n in q.notes}
        steps = list(dict.fromkeys(c for q in questions for c in cues(q.task.text)))
        self.row = {t: i for i, t in enumerate(texts)}
        self.step_row = {c: i for i, c in enumerate(steps)}
        self.is_rule = torch.tensor(list(texts.values()))
        self.notes, self.steps = self._write(brain, list(texts)), self._write(brain, steps)

    @staticmethod
    def _write(brain: Brain, texts: list[str]) -> Tensor:
        parts = [
            brain.write(pad([encode(s) for s in texts[i : i + 512]]))[0]
            for i in range(0, len(texts), 512)
        ]
        return torch.cat(parts)

    @torch.no_grad()
    def contents(
        self, questions: Sequence[Question], codecs: Codecs, r: random.Random
    ) -> list[Tensor]:
        ids = torch.tensor([self.row[n.text] for q in questions for n in q.notes])
        got = squeeze(self.notes[ids].clone(), self.is_rule[ids], codecs, r)
        return list(torch.split(got, [len(q.notes) for q in questions]))

    def steps_of(self, questions: Sequence[Question]) -> list[Tensor]:
        return [self.steps[[self.step_row[c] for c in cues(q.task.text)]] for q in questions]


def train(
    name: str,
    brain: Brain,
    codecs: Codecs,
    questions: Sequence[Question],
    seed: int,
    steps: int = STEPS,
    share_draws: int = 6000,
) -> Gate:
    """Train the gate ``name``: one of :data:`gate.GATES` or an arm ``E1`` to ``E3``."""
    arm = ARMS.get(name)
    spec = GATES["record+links"] if arm else GATES[name]
    questions = [hide(q) for q in questions] if arm else list(questions)
    texts, deck = _Texts(brain, questions), make_deck(questions, spec.conflicts)
    masked = arm is not None and arm.masked
    if masked:  # the share of unanswerable questions is measured on real draws
        r, m = (random.Random(f"{_seeds.SHARE}{x}-{seed}") for x in ("", f"-{_seeds.MASKING}"))
        lacking = sum(
            not training_label(hide_at_random(questions[draw(r, deck)], m))[0]
            for _ in range(share_draws)
        )
        share = lacking / share_draws
    else:
        one = {group(q): q for q in reversed(questions)}
        share = sum(v for k, v in MIX.items() if not solvable(one[k], spec.sees)) / 100
    torch.manual_seed(seed)
    gate = Gate(brain.d).train()
    ps = list(gate.parameters())
    optimiser = torch.optim.AdamW(ps, lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    r, m = random.Random(f"{_seeds.GATE}-{seed}"), random.Random(f"{_seeds.MASKING}-{seed}")
    meter = Meter(("picks", "decision"))
    for s in range(1, steps + 1):
        picked = [questions[draw(r, deck)] for _ in range(BATCH)]
        if masked:
            picked = [hide_at_random(q, m) for q in picked]
        labels = [training_label(q) for q in picked] if masked else None
        content, cue = texts.contents(picked, codecs, r), texts.steps_of(picked)
        if arm:
            b = masked_inputs(picked, content, cue, arm.apart, labels)
        else:
            states = [q.state for q in picked if q.state is not None] if spec.state else None
            b = gate_inputs(picked, content, cue, spec.sees, states)
        sees = SEES if arm else spec.sees
        can = [x[0] for x in labels] if labels else [solvable(q, sees) for q in picked]
        pick, lacking = gate(b)
        ls = gate_loss(pick, lacking, b["due"], torch.tensor(can), share)
        update(optimiser, ls[0] + ls[1], ps, cosine(LR, s, steps, WARMUP))
        meter.add(ls)
        if s % 200 == 0:
            print(f"step {s}  {meter.report()}", flush=True)
    return gate.eval()


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[*GATES, *(a for a in ARMS if a != "E0")])
    p.add_argument("seed", type=int)
    p.add_argument("out")
    p.add_argument("--coder", required=True, help="the C1 coder of the same seed")
    p.add_argument("--weights", default="weights", help="folder with the published weights")
    p.add_argument("--topics", type=int, default=TOPICS)
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    quiet_cpu()
    w = Path(a.weights)
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    coder = load_abstaining(a.coder, brain)
    questions = make_questions(brain, codecs, coder, a.seed, range(a.topics))
    gate = train(a.name, brain, codecs, questions, a.seed, a.steps)
    save_weights(gate, a.out, "gate", {"d_note": brain.d, "name": a.name, "seed": a.seed})


if __name__ == "__main__":
    main()
