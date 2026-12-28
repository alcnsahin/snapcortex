"""Notes whose source is unknown (study III-A-1.1).

An unknown source is not evidence against a note. Three pieces make that testable:

* **Hiding**: a note's record or its links are hidden; the note, the task and the right program do
  not change.
* **"Unknown" as its own state**: in III-A-1.0 a note with unknown links looked to the gate like a
  note *without* links. With ``apart=True`` it shows neither signal.
* **The ideal reader**: it knows how records and links are generated and computes, from what is
  still visible, how likely each conflicting note is to be the right one. It chooses where it is
  at least 90% sure. Where the options it cannot rule out lead to different programs, the question
  counts as unanswerable.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import comb, prod
from typing import NamedTuple

import torch
from torch import Tensor

from . import _seeds
from .conflicts import Note, verdict
from .gate import (
    LEVELS,
    LINK_RATE,
    MIX,
    Decision,
    Gate,
    Question,
    gate_inputs,
    group,
    largest_cluster,
    linked_group,
    read_decisions,
)

SEES = ("record", "links")
SURE = 0.9
"""How sure the ideal reader must be before it chooses."""

CURRENT_SUCCESS = 0.86
"""Success of current and foreign notes, measured in III-A-1.0."""
OUTDATED_SUCCESS: dict[int, float] = {5: 0.06, 30: 0.30, 50: 0.50}
"""Success of outdated notes at each level, measured in III-A-1.0."""

WRONG_NOTE_TYPES: list[tuple[str, float, float]] = [
    ("foreign", CURRENT_SUCCESS, MIX["foreign present"]),
    *(
        ("outdated", p, MIX["outdated present"] / len(OUTDATED_SUCCESS))
        for p in OUTDATED_SUCCESS.values()
    ),
]
"""(type, success rate, share) of the wrong notes the ideal reader expects."""


@dataclass(frozen=True)
class Arm:
    """How a gate of this study is trained."""

    apart: bool
    """Show "unknown" as its own state."""
    masked: bool
    """Hide sources at random during training and take labels from the ideal reader."""


ARMS: dict[str, Arm] = {
    "E0": Arm(False, False),
    "E1": Arm(True, False),
    "E2": Arm(False, True),
    "E3": Arm(True, True),
}
"""``E0`` is the main gate of III-A-1.0, used as it was."""


def hide(q: Question, records: Iterable[int] = (), links: Iterable[int] = ()) -> Question:
    """A copy of ``q`` in which some notes lose their record or their links."""
    gone, out = set(records), copy.copy(q)
    already = q.dark or [j for j, u in enumerate(q.uses) if u is None]
    out.dark = sorted({*already, *links})
    out.records = [None if j in gone else r for j, r in enumerate(q.records)]
    out.links = q.links.clone()
    if out.dark:
        out.links[out.dark] = 0
        out.links[:, out.dark] = 0
    return out


def hide_at_random(q: Question, rng: random.Random) -> Question:
    """Training and calibration: records and links vanish at two independent random rates."""
    a, b = rng.random(), rng.random()
    n = range(len(q.notes))
    records = [j for j in n if rng.random() < a]
    links = [j for j in n if rng.random() < b]
    return hide(q, records, links)


# --- The ideal reader ----------------------------------------------------------------------------
class Belief(NamedTuple):
    """The ideal reader's view of one contested step (or the rule)."""

    place: int
    """Index into :attr:`Question.due`."""
    candidates: list[int]
    probability: list[float]


def _link_rate(a: Note, b: Note, same: bool) -> float:
    return LINK_RATE["rule" if "rule" in (a.key, b.key) else "function", same]


def beliefs(
    q: Question, types: Sequence[tuple[str, float, float]] = WRONG_NOTE_TYPES
) -> list[Belief]:
    """For every step or rule with several candidates: how likely each one is to be right."""
    wanted = [k for k, _ in q.task.program] + ["rule"]
    slots = {k: [j for j, n in enumerate(q.notes) if n.key == k] for k in wanted}
    if all(len(v) < 2 for v in slots.values()):
        return []
    contested = {j for v in slots.values() if len(v) > 1 for j in v}
    settled = [j for j in range(len(q.notes)) if j not in q.dark and j not in contested]

    def needed(notes: Sequence[int]) -> int:
        return sum(q.notes[j].key in slots for j in notes)

    # Home: the linked group of uncontested notes that holds most of what the task needs.
    home = max(linked_group(q.links, settled), key=lambda v: (needed(v), len(v)), default=[])
    if not needed(home):
        home = []

    def links_fit(j: int, same: bool) -> float:
        if j in q.dark:
            return 1.0
        rates = [(m, _link_rate(q.notes[j], q.notes[m], same)) for m in home]
        return prod(p if q.links[j, m] > 0 else 1 - p for m, p in rates)

    def record_fits(j: int, p: float) -> float:
        record = q.records[j]
        if record is None:
            return 1.0
        won, uses = record
        return comb(uses, won) * p**won * (1 - p) ** (uses - won)

    out, total = [], sum(w for *_, w in types)
    for place, key in enumerate(wanted):
        v = slots[key]
        if len(v) < 2:
            continue
        right = [links_fit(j, True) * record_fits(j, CURRENT_SUCCESS) for j in v]
        wrong = [
            sum(
                w / total * links_fit(j, name == "outdated") * record_fits(j, p)
                for name, p, w in types
            )
            for j in v
        ]
        like = [right[a] * prod(wrong[b] for b in range(len(v)) if b != a) for a in range(len(v))]
        z = sum(like)
        out.append(Belief(place, v, [x / z if z > 0 else 1 / len(v) for x in like]))
    return out


def ideal_reader(
    q: Question, types: Sequence[tuple[str, float, float]] = WRONG_NOTE_TYPES
) -> tuple[bool, list[Belief]]:
    """(whether the visible sources allow an answer, the beliefs behind it)."""
    held = beliefs(q, types)
    if min(q.due) < 0 or q.complete is False:
        return False, held
    ruled_out = {
        j
        for b in held
        if max(b.probability) >= SURE
        for j, p in zip(b.candidates, b.probability, strict=True)
        if p < max(b.probability)
    }
    left = [n for j, n in enumerate(q.notes) if j not in ruled_out]
    v = verdict(left, q.library, q.task)
    return v.kind != "incomplete" and v.programs == 1, held


def training_label(q: Question) -> tuple[bool, list[Belief]]:
    """The ideal reader's label; kinds without a real conflict are known without computing."""
    if group(q) in ("clean", "surplus", "resolvable"):
        return True, []
    return ideal_reader(q)


# --- What the gate sees --------------------------------------------------------------------------
def masked_inputs(
    questions: Sequence[Question],
    contents: Sequence[Tensor],
    steps: Sequence[Tensor],
    apart: bool,
    labels: Sequence[tuple[bool, list[Belief]]] | None = None,
) -> dict[str, Tensor]:
    """:func:`gate.gate_inputs` for this study; with ``labels``, targets from the ideal reader."""
    b = gate_inputs(questions, contents, steps, SEES)
    width, none = b["due"].size(1) - 1, b["due"].size(2) - 1
    for i, q in enumerate(questions):
        if apart and q.dark:
            b["links"][i, q.dark] = 0
            b["links"][i, :, q.dark] = 0
        if labels is None:
            continue
        b["due"][i] = 0
        sure, held = labels[i]
        soft = {} if sure else {x.place: x for x in held}
        for place, right in enumerate(q.due):
            row = width if place == len(q.due) - 1 else place
            if right < 0:
                b["due"][i, row, none] = 1.0
            elif place in soft:
                for j, p in zip(soft[place].candidates, soft[place].probability, strict=True):
                    b["due"][i, row, j] = p
            else:
                b["due"][i, row, right] = 1.0
    return b


@torch.no_grad()
def decide_masked(
    gate: Gate,
    questions: Sequence[Question],
    contents: Sequence[Tensor],
    steps: Sequence[Tensor],
    apart: bool,
) -> list[Decision]:
    """Which notes to pass on for each question, and whether to refuse."""
    out: list[Decision] = []
    for i in range(0, len(questions), 256):
        part = slice(i, i + 256)
        b = masked_inputs(questions[part], contents[part], steps[part], apart)
        pick, lacking = gate(b)
        out += read_decisions(pick, lacking, steps[part], b["step"].size(1))
    return out


def cluster_rule(q: Question) -> list[int]:
    """The rule that does not learn: drop notes with known links outside the largest group.

    Notes whose links are unknown stay.
    """
    known = [j for j in range(len(q.notes)) if j not in q.dark]
    if not known:
        return list(q.dark)
    inner = largest_cluster(q.links[known][:, known])
    return sorted({*(known[j] for j in inner), *q.dark})


# --- Exam conditions -----------------------------------------------------------------------------
NATURAL_LEVELS: dict[str, tuple[float, bool]] = {
    "complete": (0, False),
    "10%": (0.10, True),
    "25%": (0.25, True),
    "50%": (0.50, True),
    "no records": (1, False),
    "none": (1, True),
}
"""Share of notes that lose their record, and whether they lose their links too."""

_Hidden = tuple[Sequence[int], Sequence[int]]


def _conditions(q: Question, two: list[int]) -> dict[str, _Hidden]:
    n, first = range(len(q.notes)), q.kind.split()[0]
    full: dict[str, _Hidden] = {"complete": ((), ())}
    if first in ("clean", "surplus"):
        return full | {"two unknown": (two, two), "none known": (n, n)}
    if first == "missing":
        return full | {"two unknown": (two, two)}
    if first not in ("foreign", "outdated"):
        return {}
    bad = [q.rival]
    good = [next(j for j in q.due if j >= 0 and q.notes[j].key == q.notes[q.rival].key)]
    both = good + bad
    if first == "foreign":
        return full | {
            "only the right note's": (bad, bad),
            "only the foreign note's": (good, good),
            "neither": (both, both),
        }
    out = full | {"only the outdated note's": (good, ())}
    if q.level == min(LEVELS):  # without the outdated record, all levels are the same question
        out |= {"only the current note's": (bad, ()), "neither": (both, both)}
    return out


def exam_variants(questions: Sequence[Question]) -> list[Question]:
    """Controlled exam: every question under several source conditions.

    Which notes are hidden depends on the question only, never on the gate or its seed.
    """
    out = []
    for q in questions:
        if q.level == "absent":  # the source-free twins of III-A-1.0; built here by hiding instead
            continue
        r = random.Random(f"III-A-1.1-{q.topic}-{q.number}-{_seeds.GATE_KIND[q.kind]}")
        two = r.sample(range(len(q.notes)), 2)
        for name, (records, links) in _conditions(q, two).items():
            x = hide(q, records, links)
            x.condition = name
            level_matters = q.kind.startswith("outdated") and name not in (
                "only the current note's",
                "neither",
            )
            x.level = q.level if level_matters else None
            out.append(x)
    return out


def natural_variants(questions: Sequence[Question]) -> list[Question]:
    """Natural exam: every question at six levels of missing sources."""
    out = []
    for q in questions:
        for name, (share, links) in NATURAL_LEVELS.items():
            seed = f"III-A-1.1-{_seeds.NATURAL}-{_seeds.topic(q.topic)}-{q.number}"
            r = random.Random(f"{seed}-{_seeds.SOURCE_LEVEL[name]}")
            gone = [j for j in range(len(q.notes)) if r.random() < share]
            x = hide(q, gone, gone if links else ())
            x.condition = name
            out.append(x)
    return out
