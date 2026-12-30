"""Training the nine gates of a seed of III-A-2-N.

Three steps, so that the slow one runs only once. The questions follow from the seed alone; what
the coder adds is the record of every note, and only that is stored.

    python -m snapcortex.training.transfer records 0 records.json --coder c1_0.safetensors
    python -m snapcortex.training.transfer check   0 leakage.json --records records.json
    python -m snapcortex.training.transfer train   0 gates/       --records records.json

``train`` repeats the leakage checks in the text and the solver for each arm and refuses to start
if one finds anything. ``--only number-rule/G2`` trains a single gate, ``--only upper-bound`` the
upper bound.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .. import _seeds
from ..brain import Brain, pad
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..conflicts import Note
from ..gate import Question, Reader, Record, Topic, attach_records, earn_records, gate_loss
from ..library import cues
from ..studies.asking import file_digest
from ..studies.transfer_leakage import audit, check
from ..tokenizer import encode
from ..transfer import (
    LACKING,
    MADE_UP,
    TRANSFER_LEVELS,
    ConflictQuestion,
    Drawn,
    Pools,
    TransferGate,
    arms,
    build_conflicts,
    cell_of,
    draw,
    transfer_inputs,
)
from ..weights import load_abstaining, load_brain, load_codecs, save_weights
from .common import Meter, cosine, quiet_cpu, update
from .gate import BATCH, LR, WARMUP, squeeze

STEPS = 6000
"""Twice as many as in III-A-1.0; the protocol says why."""
PARTS, TOPICS_PER_PART, PER_KIND = 4, 30, 18


# --- Questions and records -----------------------------------------------------------------------
def conflict_questions(topic: Topic) -> list[ConflictQuestion]:
    """The questions of a topic built by :func:`transfer.build_conflicts`, with their type."""
    return [q for q in topic.questions if isinstance(q, ConflictQuestion)]


def training_topics(
    seed: int, parts: int = PARTS, per_part: int = TOPICS_PER_PART, per_kind: int = PER_KIND
) -> list[Topic]:
    """The training topics of a seed.

    Numbers are dealt to four parts in turn; a topic whose libraries do not allow both kinds is
    skipped. The order of the topics matters, because questions are drawn by position.
    """
    out = []
    for part in range(parts):
        number, found = part, 0
        while found < per_part:
            topic = build_conflicts(
                f"2N-{seed}-{number}", number, "train", per_kind, (2, 3, 3, 3, 4, 5), training=True
            )
            number += parts
            if topic is not None:
                out.append(topic)
                found += 1
    return out


Records = list[list[list[Record | None]]]
"""For every topic and question: the record of each note, ``None`` if its source is unknown."""


def earn_topic_records(
    coder: AbstainingCoder, reader: Reader, topics: Sequence[Topic], stream: str
) -> Records:
    """Let the coder use every note in 12 real tasks."""
    out: Records = []
    for topic in topics:
        records, _ = earn_records(coder, reader, topic, stream, TRANSFER_LEVELS)
        attach_records(topic.questions, records)
        out.append([q.records for q in topic.questions])
    return out


def with_records(topics: Sequence[Topic], records: Records) -> list[ConflictQuestion]:
    """All questions with their records and the cell that follows from them."""
    out = []
    for topic, stored in zip(topics, records, strict=True):
        for q, row in zip(conflict_questions(topic), stored, strict=True):
            if [r is None for r in row] != [u is None for u in q.uses]:
                raise ValueError("these records belong to other questions")
            q.records = [None if r is None else (r[0], r[1]) for r in row]
            q.cell = cell_of(q)
            out.append(q)
    return out


def save_records(path: str | Path, seed: int, coder: str | Path, records: Records) -> None:
    """Write records with the digest of the coder that earned them."""
    head = {"seed": seed, "coder": file_digest(coder), "records": records}
    Path(path).write_text(json.dumps(head) + "\n", encoding="utf-8")


def load_records(path: str | Path, seed: int) -> dict[str, Any]:
    """Read what :func:`save_records` wrote."""
    stored: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
    if stored["seed"] != seed:
        raise ValueError(f"{path} holds the records of seed {stored['seed']}, not {seed}")
    return stored


# --- Training ------------------------------------------------------------------------------------
class Written:
    """Vectors of notes and steps. Only notes without a made-up fact are worth keeping."""

    def __init__(self, brain: Brain) -> None:
        self.brain = brain
        self._notes: dict[str, Tensor] = {}
        self._steps: dict[str, Tensor] = {}

    def _write(self, texts: list[str]) -> dict[str, Tensor]:
        if not texts:
            return {}
        return dict(zip(texts, self.brain.write(pad([encode(t) for t in texts]))[0], strict=True))

    @torch.no_grad()
    def notes(self, notes: Sequence[Note]) -> Tensor:
        """The notes as the brain writes them, before any compression."""
        texts = dict.fromkeys(n.text for n in notes)
        new = self._write([t for t in texts if t not in self._notes])
        out = torch.stack([new[n.text] if n.text in new else self._notes[n.text] for n in notes])
        for n in notes:
            if n.text in new and MADE_UP not in dict(n.traits):
                self._notes[n.text] = new[n.text].clone()
        return out

    @torch.no_grad()
    def steps(self, q: ConflictQuestion) -> Tensor:
        """The steps of a task."""
        return self.all_steps([q])[0]

    @torch.no_grad()
    def all_steps(self, questions: Sequence[Question]) -> list[Tensor]:
        """The steps of several tasks, written in one go."""
        parts = [cues(q.task.text) for q in questions]
        new = dict.fromkeys(x for p in parts for x in p if x not in self._steps)
        self._steps |= self._write(list(new))
        return [torch.stack([self._steps[x] for x in p]) for p in parts]


def train(
    brain: Brain,
    codecs: Codecs,
    pools: Pools,
    seed: int,
    held_out: str | None,
    arm: str,
    steps: int = STEPS,
) -> tuple[TransferGate, dict[str, Any]]:
    """Train one gate; returns it with the audit of its stream."""
    checked = audit(pools, seed, held_out, arm, steps * BATCH)
    if checked["leakage"]:
        raise ValueError(f"{checked['leakage']} questions of {arm} show a kind they must not show")
    gate = fit(brain, codecs, lambda i: draw(pools, seed, held_out, arm, i), seed, steps)
    return gate, checked


def fit(
    brain: Brain, codecs: Codecs, stream: Callable[[int], Drawn], seed: int, steps: int
) -> TransferGate:
    """Train a gate on the questions of ``stream``, which are drawn by position."""
    written = Written(brain)
    torch.manual_seed(seed)
    gate = TransferGate(brain.d).train()
    ps = list(gate.parameters())
    optimiser = torch.optim.AdamW(ps, lr=LR, weight_decay=0.01, betas=(0.9, 0.98))
    meter = Meter(("picks", "decision"))
    for s in range(1, steps + 1):
        first = (s - 1) * BATCH
        drawn = [stream(first + i) for i in range(BATCH)]
        questions = [d.question for d in drawn]
        notes = [n for q in questions for n in q.notes]
        r = random.Random(f"{_seeds.TRANSFER_SQUEEZE}-{seed}-{s}")
        with torch.no_grad():
            is_rule = torch.tensor([n.key == "rule" for n in notes])
            got = squeeze(written.notes(notes), is_rule, codecs, r)
        contents = list(torch.split(got, [len(q.notes) for q in questions]))
        b = transfer_inputs(questions, contents, [written.steps(q) for q in questions])
        pick, lacking = gate(b)
        enough = torch.tensor([not d.lacking for d in drawn])
        ls = gate_loss(pick, lacking, b["due"], enough, LACKING)
        update(optimiser, ls[0] + ls[1], ps, cosine(LR, s, steps, WARMUP))
        meter.add(ls)
        if s % 200 == 0:
            print(f"step {s}  {meter.report()}", flush=True)
    return gate.eval()


def gate_name(held_out: str | None, arm: str) -> str:
    """Name of a gate, for example ``number-rule/G2`` or ``upper-bound``."""
    if held_out is None:
        return arm.replace(" ", "-")
    return f"{held_out.replace(' ', '-').replace('/', '-')}/{arm}"


def gate_file(held_out: str | None, arm: str, seed: int) -> str:
    """File name of a gate."""
    return f"{gate_name(held_out, arm).replace('/', '_')}_{seed}.safetensors"


def main() -> None:
    """Command line."""
    names = {gate_name(h, a): (h, a) for h, a in arms()}
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("records", "check", "train"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--coder", help="records: the C1 coder of the same seed")
    p.add_argument("--records", help="check, train: file made by the first step")
    p.add_argument("--only", choices=list(names), help="train: a single gate")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    quiet_cpu()
    w: Path = a.weights
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    topics = training_topics(a.seed)
    if a.what == "records":
        if a.coder is None:
            p.error("records needs --coder")
        coder = load_abstaining(a.coder, brain)
        got = earn_topic_records(coder, Reader(brain, codecs), topics, f"train-{a.seed}")
        save_records(a.out, a.seed, a.coder, got)
        return
    if a.records is None:
        p.error(f"{a.what} needs --records")
    pools = Pools(with_records(topics, load_records(a.records, a.seed)["records"]))
    if a.what == "check":
        result = check(brain, codecs, a.seed, pools, a.steps * BATCH)
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "streams"}, indent=1))
        return
    for name, (held_out, arm) in names.items():
        if a.only not in (None, name):
            continue
        gate, checked = train(brain, codecs, pools, a.seed, held_out, arm, a.steps)
        config = {
            "d_note": brain.d,
            "name": name,
            "seed": a.seed,
            "steps": a.steps,
            "refusal follows": "the weakest pick",
            "training stream": checked["digest"],
        }
        save_weights(gate, a.out / gate_file(held_out, arm, a.seed), "transfer gate", config)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
