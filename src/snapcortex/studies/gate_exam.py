"""Study III-A, protocol III-A-1.0: every gate and every control on the same questions.

All conditions of a seed use the same coder file, the same questions and the same records, so the
only difference between two rows is which notes were passed on and whether the answer was withheld.

The control ``C1-tag``, a brain that sees the project's identity itself, is part of the recorded
answers but its training is not part of this package.
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from .. import _seeds
from ..brain import Brain
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..gate import (
    GATES,
    SOURCES,
    Decision,
    Gate,
    Question,
    Reader,
    attach_records,
    build_topic,
    decide,
    earn_records,
    largest_cluster,
    solvable,
)
from ..library import execute
from ..reading import followed
from .answers import AnswerTable
from .asking import ask, fingerprint
from .gate_decide import COLUMNS, MAIN
from .natural import earn_pack_records, natural_questions

TOPICS, CALIBRATION, TASKS, PER_PACK = range(200, 249), range(900, 912), 20, 50
NEEDLESS = 0.03
"""Refusal thresholds let this share of the answerable calibration questions be refused."""

Plan = list[tuple[list[int], bool]]
"""For each question: positions of the notes passed on, and whether the answer is withheld."""


@dataclass
class ExamParts:
    """Questions with the records that one coder earned."""

    controlled: list[Question]
    calibration: list[Question]
    natural: list[Question]


def question_digest(questions: Sequence[Question]) -> str:
    """Digest of the questions without anything that depends on a coder."""
    lines = (
        "|".join(
            map(
                str,
                (
                    q.topic,
                    q.number,
                    q.kind,
                    q.level,
                    q.task.text,
                    q.task.code,
                    [n.text for n in q.notes],
                    q.due,
                    q.rival,
                    q.tags,
                    q.links.int().tolist(),
                ),
            )
        )
        for q in questions
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def prepare(
    brain: Brain,
    codecs: Codecs,
    coder: AbstainingCoder,
    seed: int,
    packs: str | Path,
    protocol: str = "III-A-1.0",
    topics: Sequence[int] = TOPICS,
    calibration: Sequence[int] = CALIBRATION,
    tasks: int = TASKS,
    per_pack: int = PER_PACK,
    blanks: bool = True,
) -> tuple[ExamParts, Reader]:
    """Build the questions and let ``coder`` earn the record of every note in them."""
    reader = Reader(brain, codecs)

    def controlled(numbers: Sequence[int]) -> list[Question]:
        out = []
        for number in numbers:
            topic = build_topic(number, "test", tasks, blanks=blanks)
            if not blanks:  # source-free twins are made by hiding later
                topic.questions = [q for q in topic.questions if q.level != "absent"]
            if topic.questions:
                records, _ = earn_records(coder, reader, topic, f"test-{seed}")
                attach_records(topic.questions, records)
                out += topic.questions
        return out

    stream = _seeds.NATURAL_STREAM[protocol]
    natural = []
    for questions, pack_topic in natural_questions(brain, codecs, packs, per_pack, stream):
        attach_records(questions, earn_pack_records(coder, pack_topic, f"{stream}-{seed}"))
        natural += questions
    parts = ExamParts(controlled(topics), controlled(calibration), natural)
    return parts, reader


def contents(questions: Sequence[Question], reader: Reader) -> list[Tensor]:
    """What the brain reads for each question: the pack's own record, or freshly written notes."""
    return [q.content if q.content is not None else reader.notes(q.notes) for q in questions]


def part_of(content: Tensor, places: Sequence[int]) -> Tensor:
    """The contents at ``places``; empty if there are none."""
    return content[list(places)] if places else content[:0]


def answer_key(q: Question, places: Sequence[int]) -> tuple[object, ...]:
    """Two questions with equal keys show the brain exactly the same thing."""
    if q.kind == "natural":
        return (q.topic, q.number, "natural", *places)
    return (q.topic, q.number, *(q.notes[j].text for j in places))


def answer_plans(
    coder: AbstainingCoder,
    questions: Sequence[Question],
    memories: Sequence[Tensor],
    plans: Mapping[str, Plan],
) -> tuple[dict[tuple[object, ...], str], dict[str, Any]]:
    """Write code once for every distinct selection of notes: (key -> code, checks)."""
    jobs: dict[tuple[object, ...], tuple[int, list[int]]] = {}
    for plan in plans.values():
        for i, (places, _) in enumerate(plan):
            jobs.setdefault(answer_key(questions[i], places), (i, places))
    asked = [
        ((questions[i].topic, questions[i].number), part_of(memories[i], a), questions[i].task)
        for i, a in jobs.values()
    ]
    got, checks = ask(coder, asked)
    codes = {k: code for k, (code, _) in zip(jobs, got, strict=True)}
    return codes, checks | {"distinct answers": len(jobs)}


def threshold(scores: Sequence[float], answerable: Sequence[bool]) -> float:
    """The refusal threshold that withholds 3% of the answerable calibration questions."""
    kept = [s for s, ok in zip(scores, answerable, strict=True) if ok]
    return float(np.quantile(kept, 1 - NEEDLESS))


def knowable(q: Question) -> bool:
    """Whether all sources together allow an answer."""
    return bool(q.complete) if q.kind == "natural" else solvable(q, SOURCES)


def _own_state(coder: AbstainingCoder, reader: Reader, questions: Sequence[Question]) -> None:
    states = coder.first_state(
        [m.reshape(-1, coder.d) if len(m) else None for m in contents(questions, reader)],
        [q.task for q in questions],
    )
    for q, s in zip(questions, states, strict=True):
        q.state = s


def _lacking(q: Question) -> float:
    assert q.state is not None
    return float(torch.sigmoid(q.state[-1]))


@torch.no_grad()
def take_exam(
    coders: Mapping[str, AbstainingCoder],
    parts: ExamParts,
    reader: Reader,
    load_gate: Callable[[str], Gate],
    seed: int,
) -> AnswerTable:
    """Plan with every gate and control, write the code, run it and record the outcome.

    ``coders`` needs ``C1``; ``C0`` is optional. ``load_gate`` returns the trained gate by name.
    """
    main = coders["C1"]
    before = {k: fingerprint(m) for k, m in coders.items()}
    qs, cal = parts.controlled + parts.natural, parts.calibration
    for part in (parts.controlled, parts.natural, cal):
        _own_state(main, reader, part)
    memory, cal_memory = contents(qs, reader), contents(cal, reader)
    steps = [reader.steps(q.task.text) for q in qs]
    cal_steps = [reader.steps(q.task.text) for q in cal]
    everything = [list(range(len(q.notes))) for q in qs]
    cut: dict[str, float] = {}
    plans: dict[str, Plan] = {"no gate": [(a, False) for a in everything]}

    def calibrate(name: str, scores: Sequence[float], sees: Sequence[str]) -> float:
        cut[name] = threshold(scores, [solvable(q, sees) for q in cal])
        return cut[name]

    limit = calibrate("own signal", [_lacking(q) for q in cal], ())
    plans["own signal"] = [(a, _lacking(q) > limit) for a, q in zip(everything, qs, strict=True)]
    cluster = [largest_cluster(q.links) for q in qs]
    plans["cluster"] = [(a, False) for a in cluster]

    def lacking_with(
        groups: Sequence[list[int]], source: Sequence[Tensor], of: Sequence[Question]
    ) -> list[float]:
        shown = [part_of(m, a) for m, a in zip(source, groups, strict=True)]
        flat = [m.reshape(-1, main.d) if len(m) else None for m in shown]
        got: list[float] = torch.sigmoid(
            main.first_state(flat, [q.task for q in of])[:, -1]
        ).tolist()
        return got

    cal_scores = lacking_with([largest_cluster(q.links) for q in cal], cal_memory, cal)
    limit = calibrate("cluster+signal", cal_scores, ("links",))
    plans["cluster+signal"] = [
        (a, s > limit) for a, s in zip(cluster, lacking_with(cluster, memory, qs), strict=True)
    ]
    plans["tag rule"] = [([j for j, x in enumerate(q.tags) if x != 0], False) for q in qs]
    plans["upper bound"] = [(sorted(q.right_notes()), not knowable(q)) for q in qs]
    for name, spec in GATES.items():
        gate = load_gate(name)
        scores: list[Decision] = decide(gate, cal, cal_memory, cal_steps, spec.sees, spec.state)
        limit = calibrate(name, [no for _, no in scores], spec.sees)
        got = decide(gate, qs, memory, steps, spec.sees, spec.state)
        plans[name] = [(a, no > limit) for a, no in got]
    plans["random"] = _random_plan(qs, plans[MAIN], seed)

    rows: list[dict[str, Any]] = []
    checks = {}
    for coder_name, coder in coders.items():
        used = plans
        if coder_name != "C1":
            used = {k: plans[k] for k in ("no gate", "cluster", MAIN, "upper bound")}
        codes, checks[coder_name] = answer_plans(coder, qs, memory, used)
        for gate_name, plan in used.items():
            for q, (places, refused) in zip(qs, plan, strict=True):
                row = _row(q, places, refused, codes[answer_key(q, places)])
                rows.append({"coder": coder_name, "gate": gate_name} | row)
    head = {
        "seed": seed,
        "exam": {
            "controlled": question_digest(parts.controlled),
            "calibration": question_digest(cal),
            "natural": question_digest(parts.natural),
        },
        "weights unchanged": before == {k: fingerprint(m) for k, m in coders.items()},
        "checks": checks,
        "thresholds": {k: round(v, 4) for k, v in cut.items()},
    }
    return AnswerTable.from_rows(head, rows, COLUMNS)


def _random_plan(questions: Sequence[Question], model: Plan, seed: int) -> Plan:
    """As many notes and as many refusals as the main gate, but chosen by chance."""
    r = random.Random(f"{_seeds.RANDOM_GATE}-{seed}")
    natural = [q.kind == "natural" for q in questions]
    refusals = {
        k: float(
            np.mean([no for (_, no), n in zip(model, natural, strict=True) if n == k] or [False])
        )
        for k in (True, False)
    }
    return [
        (sorted(r.sample(range(len(q.notes)), len(a))), r.random() < refusals[n])
        for (a, _), q, n in zip(model, questions, natural, strict=True)
    ]


def _row(q: Question, places: Sequence[int], refused: bool, code: str) -> dict[str, Any]:
    due = q.right_notes()
    rival = q.notes[q.rival] if q.rival >= 0 else None
    contested = next((j for j in due if rival and q.notes[j].key == rival.key), None)
    sent = None
    if contested is not None:
        right, wrong = contested in places, q.rival in places
        sent = "both" if right and wrong else "right" if right else "rival" if wrong else "neither"
    return {
        "topic": str(q.topic),
        "task": q.number,
        "kind": q.kind,
        "level": q.level,
        "refused": bool(refused),
        "outcome": execute(q.library, q.task, code).outcome,
        "choice": followed(rival, q.library, q.task, code),
        "sent": sent,
        "notes": len(places),
        "needed": len(due),
        "needed sent": len(due & set(places)),
        "solvable": knowable(q),
    }
