"""Study III-A-3: the exam, its lock, and the check that came before the freeze.

    exam=snapcortex.studies.factors_exam
    python -m $exam records 98 records.json --exam 0.2 --coder c1_2.safetensors
    python -m $exam lock    98 lock.json    --exam 0.2 --records records.json
    python -m $exam take    98 seed_98.npz  --exam 0.2 --records records.json --lock lock.json \\
                                            --gates gates --only upper-bound
    python -m $exam check   98 check.json   --answers seed_98.npz

The lock lists every task with its cell before a gate exists; ``take`` stops if the exam is not,
task by task, the locked one. A row of the lock stands for a task in all five settings, so a
denominator is the same in each of them. ``--exam`` names the task list: ``1.0`` is the main
experiment, ``1.0-replication`` its replication with questions of its own, and ``0.2`` the check
before both, which needs the upper bound only. ``III-B-0.2`` is the task list of the hints; see
:mod:`snapcortex.studies.hints_exam`.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from collections.abc import Callable, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import torch

from .. import _seeds
from .._factor_names import ARMS, SETTINGS
from .._transfer_names import CUT, DECIDABLE, ORIGINS, REFUSAL_RULE, UPPER
from ..factors import SettingQuestion, differences, together
from ..gate import Reader
from ..training.common import quiet_cpu
from ..training.factors import earn_setting_records, exam_topics, gate_file, with_setting_records
from ..training.transfer import load_records, save_records
from ..transfer import TransferGate, chose_right, decide_transfer, evidence_group
from ..weights import load_abstaining, load_brain, load_codecs, load_transfer_gate
from .answers import AnswerTable
from .factors_decide import COLUMNS, PROTOCOL, SettingAnswers
from .gate_exam import question_digest
from .transfer_decide import CHOICE
from .transfer_exam import BORDERLINE, RULES, look, read_lock, records_digest, topic_interval

LoadGate = Callable[[str], tuple[TransferGate, dict[str, Any]]]


# --- The lock ------------------------------------------------------------------------------------
LOCK_COLUMNS = (
    "index",
    "topic",
    "task",
    "origin",
    "level",
    "built as",
    "cell",
    "evidence group",
    "leaning towards the wrong note",
    "borderline",
)


def lock_rows(questions: Sequence[SettingQuestion]) -> list[list[Any]]:
    """Every contested task once, with the cell and evidence group it has in all settings."""
    firsts = [group[0] for group in together(questions) if group[0].rival >= 0]
    return [
        [
            i,
            q.topic,
            q.number,
            q.kind,
            q.level,
            q.condition,
            q.cell,
            *evidence_group(q),
            BORDERLINE.get((q.condition, q.cell)),
        ]
        for i, q in enumerate(firsts)
    ]


def make_lock(seed: int, questions: Sequence[SettingQuestion]) -> dict[str, Any]:
    """Tasks, cells and denominators, to be stored before any gate is trained."""
    unequal = differences(questions)
    if any(unequal.values()):
        raise ValueError(f"the settings differ in something they must not: {unequal}")
    rows = lock_rows(questions)
    size = Counter((origin, cell) for _, _, _, origin, _, _, cell, *_ in rows)
    keys = [(s, o, c, name) for s in SETTINGS for o in ORIGINS for c, name, _ in RULES]
    return {
        "seed": seed,
        "locked at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "refusal rule": REFUSAL_RULE,
        "settings differ in": unequal,
        "measures": [
            {
                "measure": i + 1,
                "setting": s,
                "origin": o,
                "cell": c,
                "criterion": name,
                "denominator": size[o, c],
            }
            for i, (s, o, c, name) in enumerate(keys)
        ],
        "digest of the content": {
            "exam": question_digest(questions),
            "records": records_digest(questions),
        },
        "columns": list(LOCK_COLUMNS),
        "rows": rows,
    }


def compare_with_lock(lock: dict[str, Any], questions: Sequence[SettingQuestion]) -> None:
    """Stop if the exam is not, task by task and record by record, the one that was locked."""
    if lock_rows(questions) != lock["rows"]:
        raise ValueError("the exam differs from its lock")
    if records_digest(questions) != lock["digest of the content"]["records"]:
        raise ValueError("the records differ from the locked ones")


# --- The exam ------------------------------------------------------------------------------------
def take_exam(
    reader: Reader,
    questions: Sequence[SettingQuestion],
    lock: dict[str, Any],
    load_gate: LoadGate,
    arms: Sequence[str] = ARMS,
) -> AnswerTable:
    """Record what every gate does with every question. Only the choice of notes counts; no code is
    written."""
    compare_with_lock(lock, questions)
    memory, steps = look(reader, questions)
    decided, gates = {}, {}
    for arm in arms:
        gate, config = load_gate(arm)
        if (config["name"], config["seed"]) != (arm, lock["seed"]):
            raise ValueError(f"this is the gate {config['name']} of seed {config['seed']}")
        gates[arm] = {"steps": config["steps"], "training stream": config["training stream"]}
        decided[arm] = decide_transfer(gate, questions, memory, steps)
    rows: list[dict[str, Any]] = []
    for i, q in enumerate(questions):
        clash = q.rival >= 0
        group, leaning = evidence_group(q) if clash else (None, False)
        task = {
            "topic": str(q.topic),
            "task": q.number,
            "setting": q.setting,
            "origin": q.kind,
            "level": q.level,
            "built as": q.condition if clash else None,
            "decidable": q.cell == DECIDABLE or not clash,
            "evidence group": group,
            "leaning": leaning,
        }
        for arm in arms:
            sent, score = decided[arm][i]
            answer = {
                "gate": arm,
                "refused": score > CUT,
                "score": round(score, 6),
                "right": chose_right(q, sent),
                "rival": clash and q.rival in sent and q.partner not in sent,
            }
            rows.append(task | answer)
    head = {
        "protocol": PROTOCOL,
        "seed": lock["seed"],
        "refusal rule": REFUSAL_RULE,
        "gates": gates,
        "denominators": lock["measures"],
    }
    return AnswerTable.from_rows(head, rows, COLUMNS)


# --- The check before the freeze: can the gate learn this at all? --------------------------------
def check_upper_bound(table: AnswerTable) -> list[dict[str, Any]]:
    """The 40 measures of a seed, each with its raw counts and compared without rounding."""
    answers = SettingAnswers(table)
    answers.compare_with_lock()
    rules = {(cell, name): passes for cell, name, passes in RULES}
    topics = table.columns["topic"]
    out = []
    for m in table.head["denominators"]:
        cell = answers.cell(UPPER, m["setting"], m["origin"], m["cell"])
        refused = answers.refused[cell]
        chosen = answers.right[cell] & ~refused
        hits = chosen if m["criterion"] == CHOICE else refused
        n, numerator = int(cell.sum()), int(hits.sum())
        out.append(
            {
                "seed": table.head["seed"],
                **m,
                "numerator": numerator,
                "chose the right note": int(chosen.sum()),
                "did not choose the right note": int((~chosen & ~refused).sum()),
                "refused": int(refused.sum()),
                "percent": 100 * numerator / n,
                "95% interval": topic_interval(topics[cell].tolist(), hits.tolist()),
                "pass": rules[m["cell"], m["criterion"]](Fraction(numerator, n)),
            }
        )
    return out


# --- Command line --------------------------------------------------------------------------------
def _need(p: argparse.ArgumentParser, a: argparse.Namespace, *names: str) -> None:
    for name in names:
        if getattr(a, name) is None:
            p.error(f"{a.what} needs --{name}")


def _check(a: argparse.Namespace) -> None:
    table = AnswerTable.load(a.answers)
    if table.head["seed"] != a.seed:
        raise ValueError(f"{a.answers} holds the answers of seed {table.head['seed']}")
    measures = check_upper_bound(table)
    a.out.write_text(json.dumps(measures, indent=1) + "\n", encoding="utf-8")
    for m in measures:
        result = "pass" if m["pass"] else "FAIL"
        where = f"{m['setting']}, {m['origin']}, {m['cell']}, {m['criterion']}"
        print(f"{result}  {m['numerator']}/{m['denominator']}  {where}")


@torch.no_grad()
def main() -> None:
    """Command line."""
    names = {arm.replace(" ", "-"): arm for arm in ARMS}
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("records", "lock", "take", "check"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--exam", choices=list(_seeds.FACTOR_EXAM), default="1.0")
    p.add_argument("--coder", type=Path, help="records: the C1 coder of the seed modulo 8")
    p.add_argument("--records", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--gates", type=Path, help="take: folder with the trained gates")
    p.add_argument("--only", choices=list(names), help="take: a single gate")
    p.add_argument("--answers", type=Path, help="check: file made by take")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    a = p.parse_args()
    if a.what == "check":
        _need(p, a, "answers")
        _check(a)
        return
    quiet_cpu()
    topics = exam_topics(a.exam)
    if a.what == "lock":
        _need(p, a, "records")
        stored = load_records(a.records, a.seed)["records"]
        lock = make_lock(a.seed, with_setting_records(topics, stored))
        a.out.write_text(json.dumps(lock) + "\n", encoding="utf-8")
        for m in lock["measures"][: len(ORIGINS) * len(RULES)]:
            print(*list(m.values())[2:])
        return
    w: Path = a.weights
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    reader = Reader(brain, codecs)
    if a.what == "records":
        _need(p, a, "coder")
        coder = load_abstaining(a.coder, brain)
        got = earn_setting_records(coder, reader, topics, f"test-{a.seed}")
        save_records(a.out, a.seed, a.coder, got)
        return
    _need(p, a, "records", "lock", "gates")
    questions = with_setting_records(topics, load_records(a.records, a.seed)["records"])
    table = take_exam(
        reader,
        questions,
        read_lock(a.lock, a.seed),
        lambda arm: load_transfer_gate(a.gates / gate_file(arm, a.seed)),
        [names[a.only]] if a.only else ARMS,
    )
    table.save(a.out)


if __name__ == "__main__":
    main()
