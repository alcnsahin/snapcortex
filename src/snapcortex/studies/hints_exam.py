"""Study III-B: ask the gate with its hints plugged in, for the check before the freeze.

    exam=snapcortex.studies.factors_exam
    python -m $exam records 100 exam-100.json --exam III-B-0.2 --coder c1_4.safetensors
    python -m $exam lock    100 lock-100.json --exam III-B-0.2 --records exam-100.json
    python -m snapcortex.studies.hints_exam 100 seed_100.npz --records exam-100.json \\
        --lock lock-100.json --gates gates --hints hints

Tasks, records and lock come from the program of III-A-3. The gate without a hint is asked in the
setting it was trained in, and each hint in the setting it was learned in. Nothing else is asked, so
the check cannot reveal anything about transfer. :mod:`snapcortex.studies.hints_check` counts.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open

from .._factor_names import N_OLD
from .._transfer_names import CUT, DECIDABLE, REFUSAL_RULE
from ..factors import SettingQuestion
from ..gate import Reader
from ..hints import decide_with_hint, directions, gate_digest
from ..training.common import quiet_cpu
from ..training.factors import exam_topics, gate_file, with_setting_records
from ..training.hints import hint_file
from ..training.transfer import load_records
from ..transfer import TransferGate, chose_right, evidence_group
from ..weights import load_brain, load_codecs, load_transfer_gate
from .answers import AnswerTable
from .factors_exam import compare_with_lock
from .hints_check import COLUMNS, LESSONS, NO_HINT, PROTOCOL, STATES, WRITINGS
from .transfer_exam import look, read_lock

Hints = Mapping[tuple[str, str], torch.Tensor]
"""(lesson, writing) -> 64 numbers."""


def load_hints(folder: Path, seed: int, gate: str) -> dict[tuple[str, str], torch.Tensor]:
    """The eight hints of a seed. They must have been learned with this gate."""
    out: dict[tuple[str, str], torch.Tensor] = {}
    for lesson in LESSONS:
        with safe_open(folder / hint_file(lesson, seed), framework="pt") as f:
            facts = json.loads((f.metadata() or {})["config"])
            if (facts["seed"], facts["lesson"], facts["gate"]) != (seed, lesson, gate):
                raise ValueError(f"the hint for {lesson} was learned with another gate")
            out |= {(lesson, w): f.get_tensor(w) for w in WRITINGS}
    return out


def take_exam(
    reader: Reader,
    questions: Sequence[SettingQuestion],
    lock: dict[str, Any],
    gate: TransferGate,
    hints: Hints,
) -> AnswerTable:
    """Record every decision. Stops if the exam is not the locked one, or if the gate decides
    differently once the hints are gone."""
    compare_with_lock(lock, questions)
    contested = [q for q in questions if q.rival >= 0]
    ways, rows, first = directions(lock["seed"]), [], None
    for setting, hint in STATES:
        asked = [q for q in contested if q.setting == setting]
        seen = look(reader, asked)
        vector = None
        if hint != NO_HINT:
            vector = ways[WRITINGS.index(hint)] @ hints[setting, hint]
        decided = decide_with_hint(gate, asked, *seen, vector)
        if first is None:
            first = asked, seen, decided
        for q, (sent, score) in zip(asked, decided, strict=True):
            group, leaning = evidence_group(q)
            rows.append(
                {
                    "topic": str(q.topic),
                    "task": q.number,
                    "setting": setting,
                    "origin": q.kind,
                    "level": q.level,
                    "built as": q.condition,
                    "decidable": q.cell == DECIDABLE,
                    "evidence group": group,
                    "leaning": leaning,
                    "hint": hint,
                    "refused": score > CUT,
                    "score": round(score, 6),
                    "right": chose_right(q, sent),
                    "rival": q.rival in sent and q.partner not in sent,
                }
            )
    if first is None or decide_with_hint(gate, first[0], *first[1]) != first[2]:
        raise RuntimeError("the gate decides differently after the hints were unplugged")
    head = {
        "protocol": PROTOCOL,
        "seed": lock["seed"],
        "refusal rule": REFUSAL_RULE,
        "gate": gate_digest(gate),
        "same answers after unplugging": True,
        "denominators": lock["measures"],
    }
    return AnswerTable.from_rows(head, rows, COLUMNS)


@torch.no_grad()
def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    for name in ("records", "lock", "gates", "hints"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=Path("weights"))
    a = p.parse_args()
    quiet_cpu()
    w: Path = a.weights
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    stored = load_records(a.records, a.seed)["records"]
    questions = with_setting_records(exam_topics(PROTOCOL), stored)
    gate, config = load_transfer_gate(a.gates / gate_file(N_OLD, a.seed))
    if (config["name"], config["seed"]) != (N_OLD, a.seed):
        raise SystemExit(f"this is the gate {config['name']} of seed {config['seed']}")
    hints = load_hints(a.hints, a.seed, gate_digest(gate))
    lock = read_lock(a.lock, a.seed)
    take_exam(Reader(brain, codecs), questions, lock, gate, hints).save(a.out)


if __name__ == "__main__":
    main()
