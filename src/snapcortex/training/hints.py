"""Learning the hints of Study III-B from a gate's own mistakes.

The gate is the one of III-A-3 that saw conflicts in the old function form only, trained with
:mod:`snapcortex.training.factors`. It stays frozen here.

    python -m snapcortex.training.hints records  100 book.json --coder c1_4.safetensors
    python -m snapcortex.training.hints notebook 100 books/ --records book.json --gates gates
    python -m snapcortex.training.hints learn    100 hints/ --records book.json --gates gates \\
                                                 --notebooks books

``notebook`` asks the gate about new topics in one setting at a time, the *lesson*, and writes down
1,500 questions it got wrong and 1,500 it got right. Half of the right ones have a conflict the
sources settle, half have none; without them a hint would only learn to refuse everything.
Questions whose sources support the wrong note stay out, because a hint must not learn to guess
against the evidence. ``learn`` then trains 64 numbers twice from the same notebook, once for each
writing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor

from .. import _seeds
from .._factor_names import N_OLD, SETTINGS
from .._transfer_names import CUT, DECIDABLE, GROUPS
from ..brain import Brain
from ..codec import Codecs
from ..factors import (
    SettingQuestion,
    build_settings,
    differences,
    names_and_tasks,
)
from ..gate import Decision, Gate, Reader, Topic, gate_loss
from ..hints import SIZE, decide_with_hint, directions, gate_digest, plugged, rule_notes
from ..studies.factors_leakage import solver_settings, text_settings
from ..studies.transfer_exam import look
from ..transfer import NOT_ENOUGH, chose_right, evidence_group, transfer_inputs
from ..weights import load_abstaining, load_brain, load_codecs, load_transfer_gate
from .common import cosine, quiet_cpu
from .factors import (
    TASKS_PER_TOPIC,
    earn_setting_records,
    exam_topics,
    gate_file,
    training_topics,
    with_setting_records,
)
from .gate import BATCH, WARMUP, squeeze
from .transfer import Written, load_records, save_records

LESSONS = SETTINGS[:4]
"""The settings a hint is learned in: the 2x2 of III-A-3."""
WRITINGS = ("first writing", "second writing")
PARTS, TOPICS_PER_PART = 4, 15
PAGES, STEPS, LR = 1500, 2000, 1e-2
"""Mistakes in a notebook, training steps, learning rate. All three were fixed before any result."""

WRONG = "wrong"
RIGHT, RIGHT_CALM = "right, with a conflict", "right, without a conflict"
Page = tuple[int, str]
"""(position of a question among those of :func:`notebook_questions`, why it is in the notebook)."""


# --- The notebook --------------------------------------------------------------------------------
def notebook_topics(
    seed: int, parts: int = PARTS, per_part: int = TOPICS_PER_PART, tasks: int = TASKS_PER_TOPIC
) -> list[Topic]:
    """New topics, built like the gate's training topics. Their order matters."""
    numbers = [part + parts * i for part in range(parts) for i in range(per_part)]
    steps = (2, 3, 3, 3, 4, 5)
    return [
        build_settings(_seeds.notebook_topic(seed, n), n, "train", tasks, steps, True)
        for n in numbers
    ]


def is_right(q: SettingQuestion, decision: Decision) -> bool:
    """Whether the gate did the right thing. If nothing settles the question, that is refusing."""
    sent, score = decision
    if q.cell in NOT_ENOUGH:
        return score > CUT
    return score <= CUT and chose_right(q, sent)


def misled(q: SettingQuestion) -> bool:
    """Whether the sources support the wrong note."""
    return q.rival >= 0 and evidence_group(q)[0] == GROUPS[2]


def write_notebook(
    gate: Gate,
    reader: Reader,
    questions: Sequence[SettingQuestion],
    lesson: str,
    seed: int,
    pages: int = PAGES,
) -> tuple[list[Page], dict[str, int]]:
    """Ask the frozen gate; keep its mistakes in the lesson and as many right answers."""
    at = [i for i, q in enumerate(questions) if q.rival < 0 or q.setting == lesson]
    asked = [questions[i] for i in at]
    bins: dict[str, list[int]] = {WRONG: [], RIGHT: [], RIGHT_CALM: []}
    counts: Counter[str] = Counter()
    decisions = decide_with_hint(gate, asked, *look(reader, asked))
    for i, q, decision in zip(at, asked, decisions, strict=True):
        ok, clash = is_right(q, decision), q.rival >= 0
        if clash and misled(q):
            counts["left out: the sources support the wrong note"] += 1
        elif clash and not ok:
            bins[WRONG].append(i)
        elif ok and clash and q.cell == DECIDABLE:
            bins[RIGHT].append(i)
        elif ok and not clash:
            bins[RIGHT_CALM].append(i)
    r = random.Random(_seeds.notebook_draw(seed, lesson))
    size = min(pages, len(bins[WRONG]), 2 * len(bins[RIGHT]), 2 * len(bins[RIGHT_CALM])) // 2 * 2
    keep = {WRONG: size, RIGHT: size // 2, RIGHT_CALM: size // 2}
    rows = sorted((i, why) for why, found in bins.items() for i in r.sample(found, keep[why]))
    counts.update({f"candidates: {why}": len(found) for why, found in bins.items()})
    for i, why in rows:
        q = questions[i]
        counts[f"{why}: {q.kind}, {q.cell}" if q.rival >= 0 else f"{why}: {q.kind}"] += 1
    return rows, dict(counts)


def audit_notebook(
    questions: Sequence[SettingQuestion], rows: Sequence[Page], lesson: str
) -> dict[str, int]:
    """What must be 0: conflicts in another setting, in text and solver, and misleading sources."""
    found = [questions[i] for i, _ in rows]
    return {
        "not allowed, in the text": sum(bool(text_settings(q) - {lesson}) for q in found),
        "not allowed, in the solver": sum(bool(solver_settings(q)[0] - {lesson}) for q in found),
        "misleading sources": sum(map(misled, found)),
    }


def pages_digest(rows: Sequence[Page]) -> str:
    """Digest of the questions in a notebook."""
    return hashlib.sha256(json.dumps([list(r) for r in rows]).encode()).hexdigest()


# --- Learning ------------------------------------------------------------------------------------
def learn(
    gate: Gate,
    brain: Brain,
    codecs: Codecs,
    questions: Sequence[SettingQuestion],
    rows: Sequence[Page],
    seed: int,
    lesson: str,
    steps: int = STEPS,
) -> tuple[list[Tensor], list[list[float]]]:
    """Both writings of a hint, each 64 numbers, and how their losses fell (means of 200 steps).

    Half of every batch is mistakes, half is right answers. Both writings see the same questions in
    the same order, and the loss is that of the gate's own training.
    """
    before = gate_digest(gate)
    for p in gate.parameters():
        p.requires_grad_(False)
    bad = [questions[i] for i, why in rows if why == WRONG]
    good = [questions[i] for i, why in rows if why != WRONG]
    lacking = sum(questions[i].cell in NOT_ENOUGH for i, _ in rows) / len(rows)
    written, hints, curves = Written(brain), [], []
    for way in directions(seed):
        x = torch.zeros(SIZE, requires_grad=True)
        optimiser = torch.optim.AdamW([x], lr=LR, weight_decay=0.0, betas=(0.9, 0.98))
        losses = []
        for s in range(1, steps + 1):
            r = random.Random(_seeds.hint_batch(seed, lesson, s))
            part = r.choices(bad, k=BATCH // 2) + r.choices(good, k=BATCH // 2)
            notes = [n for q in part for n in q.notes]
            is_rule = torch.tensor([n.key == "rule" for n in notes])
            squeezing = random.Random(_seeds.hint_squeeze(seed, lesson, s))
            with torch.no_grad():
                got = squeeze(written.notes(notes), is_rule, codecs, squeezing)
            contents = list(torch.split(got, [len(q.notes) for q in part]))
            b = transfer_inputs(part, contents, written.all_steps(part))
            enough = torch.tensor([q.cell not in NOT_ENOUGH for q in part])
            with plugged(gate, rule_notes(part, b["note"].size(1)), way @ x):
                pick, refusal = gate(b)
            loss = sum(gate_loss(pick, refusal, b["due"], enough, lacking), torch.zeros(()))
            for g in optimiser.param_groups:
                g["lr"] = LR * cosine(1, s, steps, WARMUP)
            optimiser.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            optimiser.step()
            losses.append(float(loss.detach()))
        hints.append(x.detach())
        parts = [losses[i : i + 200] for i in range(0, steps, 200)]
        curves.append([round(sum(p) / len(p), 4) for p in parts])
    if gate_digest(gate) != before:
        raise RuntimeError("the gate changed while a hint was learned")
    return hints, curves


def hint_file(lesson: str, seed: int) -> str:
    """File name of a hint, for example ``hint_N-func_100.safetensors``."""
    return f"hint_{lesson}_{seed}.safetensors"


# --- Command line --------------------------------------------------------------------------------
def notebook_questions(topics: Sequence[Topic], stored: dict[str, Any]) -> list[SettingQuestion]:
    """The questions of the notebook topics with their records; the settings must be equal."""
    questions = with_setting_records(topics, stored["records"])
    if any(differences(questions).values()):
        raise SystemExit("the settings differ in something they must not")
    return questions


def check_apart(questions: Sequence[SettingQuestion], seed: int) -> dict[str, int]:
    """Names and tasks the notebook topics share with the exam and with the gate's training.

    The number of invented names is limited, so single names do occur in two sets of training
    topics. No task may, and no name of the exam.
    """
    names, tasks = names_and_tasks(questions)
    exam = names_and_tasks(q for t in exam_topics("III-B-0.2") for q in t.questions)
    gate = names_and_tasks(q for t in training_topics(seed) for q in t.questions)
    found = {
        "names shared with the exam": len(names & exam[0]),
        "tasks shared with the exam": len(tasks & exam[1]),
        "tasks shared with the gate's training": len(tasks & gate[1]),
    }
    if any(found.values()):
        raise SystemExit(f"these questions are not new: {found}")
    return found | {"names shared with the gate's training": len(names & gate[0])}


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("records", "notebook", "learn"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--coder", type=Path, help="records: the C1 coder of the seed modulo 8")
    p.add_argument("--records", type=Path, help="notebook, learn: file made by the first step")
    p.add_argument("--gates", type=Path, help="notebook, learn: folder with the N-old gate")
    p.add_argument("--notebooks", type=Path, help="learn: folder made by the second step")
    p.add_argument("--only", choices=LESSONS, help="a single lesson")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    a = p.parse_args()
    needed = {"records": ("coder",), "notebook": ("records", "gates")}
    for name in needed.get(a.what, ("records", "gates", "notebooks")):
        if getattr(a, name) is None:
            p.error(f"{a.what} needs --{name}")
    quiet_cpu()
    w: Path = a.weights
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    topics = notebook_topics(a.seed)
    if a.what == "records":
        coder, stream = load_abstaining(a.coder, brain), f"{_seeds.NOTEBOOK_TOPICS}-{a.seed}"
        got = earn_setting_records(coder, Reader(brain, codecs), topics, stream)
        save_records(a.out, a.seed, a.coder, got)
        return
    questions = notebook_questions(topics, load_records(a.records, a.seed))
    gate, config = load_transfer_gate(a.gates / gate_file(N_OLD, a.seed))
    if (config["name"], config["seed"]) != (N_OLD, a.seed):
        raise SystemExit(f"this is the gate {config['name']} of seed {config['seed']}")
    a.out.mkdir(parents=True, exist_ok=True)
    apart = check_apart(questions, a.seed) if a.what == "notebook" else {}
    for lesson in [a.only] if a.only else LESSONS:
        name = f"notebook-{lesson}-{a.seed}.json"
        if a.what == "notebook":
            rows, counts = write_notebook(gate, Reader(brain, codecs), questions, lesson, a.seed)
            audit = audit_notebook(questions, rows, lesson)
            if any(audit.values()):
                raise SystemExit(f"{lesson}: the notebook holds what it must not hold: {audit}")
            book = {
                "seed": a.seed,
                "lesson": lesson,
                "gate": gate_digest(gate),
                "apart": apart,
                "audit": audit,
                "counts": counts,
                "digest": pages_digest(rows),
                "pages": rows,
            }
            (a.out / name).write_text(json.dumps(book) + "\n", encoding="utf-8")
        else:
            book = json.loads((a.notebooks / name).read_text(encoding="utf-8"))
            rows = [(i, why) for i, why in book["pages"]]
            if (book["gate"], book["digest"]) != (gate_digest(gate), pages_digest(rows)):
                raise SystemExit(f"{name} was written for another gate, or changed since")
            hints, curves = learn(gate, brain, codecs, questions, rows, a.seed, lesson)
            facts = {"seed": a.seed, "lesson": lesson, "gate": book["gate"], "losses": curves}
            meta = {"kind": "hint", "config": json.dumps(facts)}
            tensors = dict(zip(WRITINGS, hints, strict=True))
            save_file(tensors, a.out / hint_file(lesson, a.seed), metadata=meta)
        print(lesson, "done", flush=True)


if __name__ == "__main__":
    main()
