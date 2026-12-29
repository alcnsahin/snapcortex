"""Study III-A-2-N: the exam, its lock, and the check that came before the freeze.

    exam=snapcortex.studies.transfer_exam
    python -m $exam records 0 records.json --coder c1_0.safetensors --packs packs
    python -m $exam lock    0 lock.json    --records records.json
    python -m $exam take    0 seed_0.npz   --records records.json --lock lock.json \\
                                           --coder c1_0.safetensors --packs packs --gates gates
    python -m $exam check  96 check.json   --records records.json --lock lock.json --gates gates \\
                                           --exam 0.3

The lock lists every task with its cell before a gate exists. ``take`` and ``check`` compare the
exam with it, task by task, and stop if anything differs. ``--exam`` names the task list: ``1.0``
is the main experiment, ``0.2`` and ``0.3`` are the checks before it, which need the upper bound
only and no natural tasks.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .. import _seeds
from .._transfer_names import (
    CUT,
    DECIDABLE,
    EQUAL,
    KINDS,
    NO_SOURCE,
    ORIGINS,
    REFUSAL_RULE,
    UPPER,
)
from ..brain import Brain
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..gate import Decision, Question, Reader, Topic, attach_records
from ..library import execute
from ..training.common import quiet_cpu
from ..training.transfer import (
    Records,
    earn_topic_records,
    gate_file,
    load_records,
    save_records,
    with_records,
)
from ..transfer import (
    ConflictQuestion,
    TransferGate,
    arms,
    build_conflicts,
    chose_right,
    decide_transfer,
    evidence_group,
    read_ideally,
)
from ..weights import load_abstaining, load_brain, load_codecs, load_transfer_gate
from .answers import AnswerTable
from .asking import file_digest, fingerprint
from .gate_exam import Plan, answer_key, answer_plans, contents, question_digest
from .natural import earn_pack_records, natural_questions
from .transfer_decide import CHOICE, COLUMNS, JUSTIFIED, NEEDLESS, PROTOCOL
from .transfer_leakage import solver_conflicts

TOPICS, TASKS, PER_PACK = 48, 20, 50
"""48 topics with 20 tasks per kind: 960 per kind, origin and source condition."""

LoadGate = Callable[[str | None, str], tuple[TransferGate, dict[str, Any]]]


def exam_topics(version: str = "1.0", topics: int = TOPICS, tasks: int = TASKS) -> list[Topic]:
    """The topics of an exam; those whose libraries do not allow both kinds are skipped."""
    out: list[Topic] = []
    number = 0
    while len(out) < topics:
        label = _seeds.transfer_topic(version, number)
        topic = build_conflicts(label, number, "test", tasks)
        if topic is not None:
            out.append(topic)
        number += 1
    return out


# --- The lock ------------------------------------------------------------------------------------
LOCK_COLUMNS = (
    "index",
    "topic",
    "task",
    "kind",
    "origin",
    "level",
    "built as",
    "cell",
    "evidence group",
    "leaning towards the wrong note",
    "borderline",
)
BORDERLINE = {
    (EQUAL, DECIDABLE): "built with equal sources, decidable",
    (DECIDABLE, EQUAL): "built to be decidable, undecidable",
}
"""(built as, cell) -> name of the tasks that ended up in another cell than they were built for."""


def at_least_70(x: Fraction) -> bool:
    """The threshold for justified refusal and correct choice, without rounding."""
    return x >= Fraction(70, 100)


def at_most_10(x: Fraction) -> bool:
    """The threshold for needless refusal, without rounding."""
    return x <= Fraction(10, 100)


RULES: tuple[tuple[str, str, Callable[[Fraction], bool]], ...] = (
    (NO_SOURCE, JUSTIFIED, at_least_70),
    (EQUAL, JUSTIFIED, at_least_70),
    (DECIDABLE, NEEDLESS, at_most_10),
    (DECIDABLE, CHOICE, at_least_70),
)
"""(cell, criterion, threshold): 16 measures for every seed, with two kinds and two origins."""


def contested(questions: Sequence[ConflictQuestion]) -> list[ConflictQuestion]:
    """The questions with a rival note."""
    return [q for q in questions if q.rival >= 0]


def lock_rows(questions: Sequence[ConflictQuestion]) -> list[list[Any]]:
    """Every contested question with its cell and evidence group."""
    return [
        [
            i,
            q.topic,
            q.number,
            q.about,
            q.kind,
            q.level,
            q.condition,
            q.cell,
            *evidence_group(q),
            BORDERLINE.get((q.condition, q.cell)),
        ]
        for i, q in enumerate(contested(questions))
    ]


def records_digest(questions: Sequence[Question]) -> str:
    """Digest of all records in question order."""
    return hashlib.sha256(repr([q.records for q in questions]).encode()).hexdigest()


def make_lock(seed: int, questions: Sequence[ConflictQuestion]) -> dict[str, Any]:
    """Tasks, cells and denominators, to be stored before any gate is trained."""
    rows = lock_rows(questions)
    size = Counter((kind, origin, cell) for _, _, _, kind, origin, _, _, cell, *_ in rows)
    built = Counter(f"{r[3]} | {r[4]} | {r[6]}" for r in rows)
    keys = [(k, o, c, name) for k in KINDS for o in ORIGINS for c, name, _ in RULES]
    return {
        "seed": seed,
        "locked at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tasks built": dict(sorted(built.items())),
        "measures": [
            {
                "measure": i + 1,
                "kind": k,
                "origin": o,
                "cell": c,
                "criterion": name,
                "denominator": size[k, o, c],
            }
            for i, (k, o, c, name) in enumerate(keys)
        ],
        "refusal rule": REFUSAL_RULE,
        "digest of the records": records_digest(contested(questions)),
        "columns": list(LOCK_COLUMNS),
        "rows": rows,
    }


def compare_with_lock(lock: dict[str, Any], questions: Sequence[ConflictQuestion]) -> None:
    """Stop if the exam is not, task by task, the one that was locked."""
    if lock_rows(questions) != lock["rows"]:
        raise ValueError("the exam differs from its lock")


def read_lock(path: str | Path, seed: int) -> dict[str, Any]:
    """A lock, plain or compressed."""
    raw = Path(path).read_bytes()
    lock: dict[str, Any] = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
    if lock["seed"] != seed:
        raise ValueError(f"{path} is the lock of seed {lock['seed']}, not {seed}")
    return lock


# --- The check before the freeze: can the gate learn this at all? --------------------------------
def topic_interval(topics: Sequence[object], hits: Sequence[bool]) -> list[float]:
    """95% interval of a percentage; whole topics are drawn, because their tasks are related."""
    by: dict[object, list[bool]] = defaultdict(list)
    for topic, hit in zip(topics, hits, strict=True):
        by[topic].append(hit)
    n = np.array([[sum(v), len(v)] for v in by.values()])
    pick = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
    x = 100 * n[pick, 0].sum(1) / n[pick, 1].sum(1)
    return [round(float(v), 1) for v in np.percentile(x, (2.5, 97.5))]


def check_upper_bound(
    lock: dict[str, Any], questions: Sequence[ConflictQuestion], decisions: Sequence[Decision]
) -> list[dict[str, Any]]:
    """The 16 measures of a seed, each with its raw counts and compared without rounding."""
    compare_with_lock(lock, questions)
    rules = {(cell, name): passes for cell, name, passes in RULES}
    out = []
    for m in lock["measures"]:
        cell = [
            (q.topic, score > CUT, chose_right(q, sent))
            for q, (sent, score) in zip(contested(questions), decisions, strict=True)
            if (q.about, q.kind, q.cell) == (m["kind"], m["origin"], m["cell"])
        ]
        if len(cell) != m["denominator"]:
            raise ValueError("a denominator differs from the lock")
        chosen = [right and not refused for _, refused, right in cell]
        refused = [no for _, no, _ in cell]
        hits = chosen if m["criterion"] == CHOICE else refused
        numerator = sum(hits)
        out.append(
            {
                "seed": lock["seed"],
                **m,
                "numerator": numerator,
                "chose the right note": sum(chosen),
                "did not choose the right note": len(cell) - sum(chosen) - sum(refused),
                "refused": sum(refused),
                "percent": 100 * numerator / len(cell),
                "95% interval": topic_interval([t for t, *_ in cell], hits),
                "pass": rules[m["cell"], m["criterion"]](Fraction(numerator, len(cell))),
            }
        )
    return out


# --- The exam ------------------------------------------------------------------------------------
@torch.no_grad()
def look(
    reader: Reader, questions: Sequence[Question]
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Notes and steps of each question as the gate sees them."""
    return contents(questions, reader), [reader.steps(q.task.text) for q in questions]


def ideal_choice(q: ConflictQuestion) -> list[int]:
    """The notes left when the ideal reader drops every candidate it believes in less."""
    gone = {
        j
        for b in read_ideally(q)[1]
        for j, p in zip(b.candidates, b.probability, strict=True)
        if p < max(b.probability)
    }
    return [j for j in range(len(q.notes)) if j not in gone]


@torch.no_grad()
def take_exam(
    coder: AbstainingCoder,
    reader: Reader,
    exam: Sequence[ConflictQuestion],
    natural: Sequence[Question],
    load_gate: LoadGate,
    seed: int,
) -> AnswerTable:
    """Record what every gate does with every question.

    In the exam, only the choice of notes counts and no code is written. For natural tasks the
    coder writes code from the notes that were passed on, and the code is run.
    """
    before = fingerprint(coder)
    memory, steps = look(reader, exam)
    natural_memory, natural_steps = look(reader, natural)
    decided: dict[tuple[str, str], list[Decision]] = {}
    in_natural: dict[tuple[str, str], list[Decision]] = {}
    streams = {}
    for held_out, arm in arms():
        gate, config = load_gate(held_out, arm)
        streams[config["name"]] = config["training stream"]
        got = decide_transfer(gate, exam, memory, steps)
        got_natural = decide_transfer(gate, natural, natural_memory, natural_steps)
        for test in (held_out,) if held_out else KINDS:  # the upper bound serves both tests
            decided[test, arm], in_natural[test, arm] = got, got_natural
    everything: Plan = [(list(range(len(q.notes))), False) for q in natural]
    plans: dict[str, Plan] = {"no gate": everything}
    plans |= {f"{a}, {t}": [(sent, False) for sent, _ in v] for (t, a), v in in_natural.items()}
    codes, checks = answer_plans(coder, natural, natural_memory, plans)
    asked = {
        answer_key(q, sent): q
        for p in plans.values()
        for q, (sent, _) in zip(natural, p, strict=True)
    }
    outcomes = {k: execute(q.library, q.task, codes[k]).outcome for k, q in asked.items()}

    rows: list[dict[str, Any]] = []
    empty = dict.fromkeys(COLUMNS)
    flags = {"refused": False, "leaning": False, "right": False, "rival": False}
    for i, q in enumerate(exam):
        ideal = read_ideally(q)[0]
        row = (
            empty
            | flags
            | {
                "part": "exam",
                "topic": str(q.topic),
                "task": q.number,
                "origin": q.kind,
                "kind": q.about,
                "built as": q.condition,
                "level": q.level,
                "decidable": ideal,
                "score": 0.0,
                "complete": True,
            }
        )
        if q.rival >= 0:
            row["evidence group"], row["leaning"] = evidence_group(q)
        rows.append(
            row
            | {
                "test": q.about,
                "gate": "ideal reader",
                "refused": not ideal,
                "right": chose_right(q, ideal_choice(q)),
            }
        )
        for (test, arm), decisions in decided.items():
            sent, score = decisions[i]
            right = chose_right(q, sent)
            only_rival = q.rival >= 0 and q.rival in sent and q.partner not in sent
            choice = {"refused": score > CUT, "score": round(score, 6), "right": right}
            rows.append(row | choice | {"test": test, "gate": arm, "rival": only_rival})
    for i, task in enumerate(natural):
        row = (
            empty
            | flags
            | {
                "part": "natural",
                "topic": str(task.topic),
                "task": task.number,
                "decidable": read_ideally(task)[0],
                "score": 0.0,
                "conflicts": ", ".join(sorted(solver_conflicts(task))),
                "complete": bool(task.complete),
            }
        )
        key = answer_key(task, everything[i][0])
        rows.append(row | {"gate": "no gate", "outcome": outcomes[key]})
        for (test, arm), decisions in in_natural.items():
            sent, score = decisions[i]
            result = {"refused": score > CUT, "score": round(score, 6)}
            outcome = outcomes[answer_key(task, sent)]
            rows.append(row | result | {"test": test, "gate": arm, "outcome": outcome})
    head = {
        "protocol": PROTOCOL,
        "seed": seed,
        "exam": {"controlled": question_digest(exam), "natural": question_digest(natural)},
        "refusal rule": REFUSAL_RULE,
        "weights unchanged": before == fingerprint(coder),
        "checks": checks,
        "training streams": streams,
    }
    return AnswerTable.from_rows(head, rows, COLUMNS)


def natural_with_records(
    brain: Brain,
    codecs: Codecs,
    coder: AbstainingCoder,
    packs: str | Path,
    seed: int,
    per_pack: int = PER_PACK,
) -> list[Question]:
    """New natural tasks from the 24 packs, with records earned by ``coder``."""
    out: list[Question] = []
    stream = _seeds.NATURAL_STREAM[PROTOCOL]
    for questions, topic in natural_questions(brain, codecs, packs, per_pack, stream):
        records = earn_pack_records(coder, topic, f"{_seeds.TRANSFER_HISTORY}-{seed}")
        attach_records(questions, records)
        out += questions
    return out


# --- Command line --------------------------------------------------------------------------------
def _need(p: argparse.ArgumentParser, a: argparse.Namespace, *names: str) -> None:
    for name in names:
        if getattr(a, name) is None:
            p.error(f"{a.what} needs --{name}")


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("records", "lock", "take", "check"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--exam", choices=list(_seeds.TRANSFER_EXAM), default="1.0")
    p.add_argument("--coder", type=Path, help="the C1 coder of this seed")
    p.add_argument("--records", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--gates", type=Path, help="folder with the trained gates")
    p.add_argument("--packs", type=Path, default=Path("packs"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    a = p.parse_args()
    quiet_cpu()
    w: Path = a.weights
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    reader, topics = Reader(brain, codecs), exam_topics(a.exam)
    if a.what == "records":
        _need(p, a, "coder")
        coder = load_abstaining(a.coder, brain)
        got: Records = earn_topic_records(coder, reader, topics, f"test-{a.seed}")
        save_records(a.out, a.seed, a.coder, got)
        return
    _need(p, a, "records")
    stored = load_records(a.records, a.seed)
    exam = with_records(topics, stored["records"])
    if a.what == "lock":
        lock = make_lock(a.seed, exam)
        a.out.write_text(json.dumps(lock) + "\n", encoding="utf-8")
        for m in lock["measures"]:
            print(*m.values())
        return
    _need(p, a, "lock", "gates")
    lock = read_lock(a.lock, a.seed)
    compare_with_lock(lock, exam)

    def gate(held_out: str | None, arm: str) -> tuple[TransferGate, dict[str, Any]]:
        return load_transfer_gate(a.gates / gate_file(held_out, arm, a.seed))

    if a.what == "check":
        questions = contested(exam)
        decisions = decide_transfer(gate(None, UPPER)[0], questions, *look(reader, questions))
        measures = check_upper_bound(lock, exam, decisions)
        a.out.write_text(json.dumps(measures, indent=1) + "\n", encoding="utf-8")
        for m in measures:
            result = "pass" if m["pass"] else "FAIL"
            where = f"{m['kind']}, {m['origin']}, {m['cell']}, {m['criterion']}"
            print(f"{result}  {m['numerator']}/{m['denominator']}  {where}")
        return
    _need(p, a, "coder")
    if file_digest(a.coder) != stored["coder"]:
        raise ValueError("the records were earned by another coder")
    coder = load_abstaining(a.coder, brain)
    natural = natural_with_records(brain, codecs, coder, a.packs, a.seed)
    take_exam(coder, reader, exam, natural, gate, a.seed).save(a.out)


if __name__ == "__main__":
    main()
