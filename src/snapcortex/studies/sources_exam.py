"""Study III-A-1.1: the gates E0 to E3 when some or all sources are missing."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Callable, Sequence
from typing import Any

import torch

from .. import _seeds
from ..coder import AbstainingCoder
from ..gate import Gate, Question, Reader
from ..library import execute
from ..reading import followed
from ..sources import (
    ARMS,
    cluster_rule,
    decide_masked,
    exam_variants,
    hide_at_random,
    ideal_reader,
    natural_variants,
)
from .answers import AnswerTable
from .asking import fingerprint
from .gate_exam import (
    ExamParts,
    Plan,
    answer_key,
    answer_plans,
    contents,
    question_digest,
    threshold,
)
from .sources_decide import COLUMNS

PROTOCOL = "III-A-1.1"
TOPICS, CALIBRATION = range(300, 349), range(920, 932)


def masking_digest(questions: Sequence[Question]) -> str:
    """Digest of which sources are hidden in which question."""
    lines = (
        f"{q.topic}|{q.number}|{q.kind}|{q.level}|{q.condition}|"
        f"{[j for j, x in enumerate(q.records) if x is None]}|{q.dark}"
        for q in questions
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


@torch.no_grad()
def take_exam(
    coder: AbstainingCoder,
    parts: ExamParts,
    reader: Reader,
    load_gate: Callable[[str], Gate],
    seed: int,
    old_threshold: float,
) -> AnswerTable:
    """Record every arm on every variant.

    ``parts`` come from :func:`gate_exam.prepare` with ``blanks=False``. ``old_threshold`` is the
    one ``E0`` was used with in III-A-1.0; ``E0, new threshold`` is reported for description only.
    """
    before = fingerprint(coder)
    r = random.Random(f"III-A-1.1-{_seeds.CALIBRATION}")
    qs = exam_variants(parts.controlled) + natural_variants(parts.natural)
    cal = [hide_at_random(q, r) for q in parts.calibration]
    can, cal_can = [ideal_reader(q)[0] for q in qs], [ideal_reader(q)[0] for q in cal]
    memory, cal_memory = contents(qs, reader), contents(cal, reader)
    steps = [reader.steps(q.task.text) for q in qs]
    cal_steps = [reader.steps(q.task.text) for q in cal]
    plans: dict[str, Plan] = {
        "no gate": [(list(range(len(q.notes))), False) for q in qs],
        "cluster": [(cluster_rule(q), False) for q in qs],
        "upper bound": [(sorted(q.right_notes()), not c) for q, c in zip(qs, can, strict=True)],
    }
    cut: dict[str, float] = {}
    for name, arm in ARMS.items():
        gate = load_gate(name)
        scores = [no for _, no in decide_masked(gate, cal, cal_memory, cal_steps, arm.apart)]
        fresh = threshold(scores, cal_can)
        got = decide_masked(gate, qs, memory, steps, arm.apart)
        cut[name] = old_threshold if name == "E0" else fresh
        if name == "E0":
            cut["E0, new threshold"] = fresh
            plans["E0, new threshold"] = [(a, no > fresh) for a, no in got]
        plans[name] = [(a, no > cut[name]) for a, no in got]
    codes, checks = answer_plans(coder, qs, memory, plans)
    outcomes: dict[tuple[object, ...], str] = {}
    rows: list[dict[str, Any]] = []
    for name, plan in plans.items():
        for q, ideal, (places, refused) in zip(qs, can, plan, strict=True):
            key, due = answer_key(q, places), q.right_notes()
            if key not in outcomes:
                outcomes[key] = execute(q.library, q.task, codes[key]).outcome
            rival = q.notes[q.rival] if q.rival >= 0 else None
            rows.append(
                {
                    "gate": name,
                    "topic": str(q.topic),
                    "task": q.number,
                    "kind": q.kind,
                    "level": q.level,
                    "condition": q.condition,
                    "refused": bool(refused),
                    "outcome": outcomes[key],
                    "choice": followed(rival, q.library, q.task, codes[key]),
                    "notes": len(places),
                    "needed": len(due),
                    "needed sent": len(due & set(places)),
                    "answerable": bool(ideal),
                    "complete": min(q.due) >= 0 if q.complete is None else q.complete,
                }
            )
    head = {
        "seed": seed,
        "exam": {
            "controlled": question_digest(parts.controlled),
            "calibration": question_digest(parts.calibration),
            "natural": question_digest(parts.natural),
        },
        "masking": masking_digest(qs),
        "weights unchanged": before == fingerprint(coder),
        "checks": checks,
        "thresholds": {k: round(v, 4) for k, v in cut.items()},
    }
    return AnswerTable.from_rows(head, rows, COLUMNS)
