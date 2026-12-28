"""Conflicts that differ in one kind of fact, for the near-transfer study (III-A-2-N).

Can a gate that learned to refuse in one kind of conflict also refuse in another it has never seen?
To ask that cleanly, two clashing notes may differ in exactly one fact:

* **number rule**: how a library wants its numbers,
* **start/end call**: which calls open and close a chain.

Both facts stand in the rule note, so a success is *near* transfer only. The rival is ``foreign``
(links can expose it) or ``outdated`` (its record can). Every conflict is built three times: with
sources that should settle it, with the sources of both notes erased, and with sources that are
known but equal. What the right behaviour is does not follow from that construction. The ideal
reader of :mod:`snapcortex.sources` decides it, see :func:`cell_of`.

The random stream of every training question depends on the seed and its position alone
(:func:`draw`). Changing the arm changes only the questions with a conflict.
"""

from __future__ import annotations

import copy
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import torch
from torch import Tensor

from ._transfer_names import (
    ARMS,
    CALLS,
    DECIDABLE,
    EQUAL,
    GROUPS,
    KINDS,
    NO_SOURCE,
    NUMBER,
    ORIGINS,
    OTHER,
    UPPER,
)
from .conflicts import Note, function, rule, verdict
from .gate import (
    LEVELS,
    LINK_RATE,
    Decision,
    Gate,
    PastKey,
    Question,
    RecordKey,
    Topic,
    gate_inputs,
    read_decisions,
)
from .library import QUIRKS, Library, Split, invent_name, make_library, make_task
from .sources import CURRENT_SUCCESS, OUTDATED_SUCCESS, SEES, Belief, beliefs, ideal_reader

EQUAL_LEVEL = 100
TRANSFER_LEVELS: dict[int, float] = {**LEVELS, EQUAL_LEVEL: 2.0}
"""Like :data:`gate.LEVELS`; at 100 all uses of the outdated note came before the change."""

EXPECTED: list[tuple[str, float, float]] = [
    ("foreign", CURRENT_SUCCESS, 14),
    *(("outdated", p, 6) for p in OUTDATED_SUCCESS.values()),
    ("outdated", CURRENT_SUCCESS, 7),
]
"""(type, success rate, share) of the wrong notes the ideal reader expects in this study. The last
one is the rival with equal sources: nothing visible sets it apart from the right note."""


@dataclass
class ConflictQuestion(Question):
    """A question about one kind of fact.

    ``kind`` holds only where the rival comes from (or ``clean``, ``extra notes``,
    ``missing note``, ``artificial``) and ``condition`` how the sources were built.
    """

    about: str = ""
    """The kind of fact two notes disagree in, or would disagree in if there were a rival."""
    cell: str = ""
    """What the ideal reader makes of it: one of :data:`CELLS`; for questions without a rival,
    the same as ``kind``. Known only after the records have been earned."""

    @property
    def partner(self) -> int:
        """Position of the right note that the rival contradicts."""
        key = self.notes[self.rival].key
        return next(j for j, n in enumerate(self.notes) if n.key == key and j != self.rival)


# --- Building questions --------------------------------------------------------------------------
def differ_only_in(a: Library, b: Library, kind: str) -> bool:
    """Whether the rules of ``a`` and ``b`` disagree in this kind of fact and in nothing else."""
    if a.style != b.style or a.number_first != b.number_first:
        return False
    if kind == NUMBER:
        return a.style == "func" and a.quirk != b.quirk
    return a.style == "chain" and a.quirk == b.quirk


def earlier_version(rng: random.Random, library: Library, kind: str, split: Split) -> Library:
    """The library before exactly one fact changed."""
    old = copy.copy(library)
    old.functions, old._namespace = dict(library.functions), {}
    if kind == CALLS:
        used = {*library.functions.values(), library.wrap, library.out, library.name}
        old.wrap, old.out = invent_name(rng, used, split), invent_name(rng, used, split)
    else:
        old.quirk = rng.choice([q for q in QUIRKS if q != library.quirk])
    return old


class _Shown(NamedTuple):
    """A note in a question."""

    note: Note
    record: RecordKey
    home: int
    """Library whose notes it is linked with."""


def build_conflicts(
    label: str,
    number: int,
    split: Split,
    per_kind: int,
    steps: Sequence[int] = (3,),
    training: bool = False,
) -> Topic | None:
    """All questions of a topic, or ``None`` if its eight libraries do not allow both kinds.

    In an exam, one task becomes one question per origin and source condition, plus one without a
    rival. In ``training`` there are more levels, more notes and more kinds without a rival.
    """
    r = random.Random(f"III-A-{split}-{label}")
    libraries = [make_library(r, split, 14) for _ in range(8)]
    out: list[Question] = []
    past: dict[PastKey, tuple[Library, Library, str | None]] = {}
    task_number = 0
    for about in KINDS:
        made = 0
        fits = [
            i
            for i, a in enumerate(libraries)
            if any(differ_only_in(a, b, about) for j, b in enumerate(libraries) if j != i)
        ]
        for _ in range(per_kind * 200 if fits else 0):
            if made == per_kind:
                break
            li = r.choice(fits)
            library = libraries[li]
            task = make_task(r, library, r.choice(steps))
            keys = [k for k, _ in task.program]
            if all(n is None for _, n in task.program):
                continue
            far = [i for i, o in enumerate(libraries) if i != li]
            alien = r.choice([i for i in far if differ_only_in(library, libraries[i], about)])
            old = earlier_version(r, library, about, split)
            foreign, outdated = rule(libraries[alien]), rule(old)
            base = [_Shown(rule(library), (number, li, "rule"), li)]
            base += [
                _Shown(function(library, k, "signature", r), (number, li, k), li) for k in keys
            ]
            right = [x.note for x in base]
            if any(
                n.text == right[0].text or verdict([*right, n], library, task).kind != "ambiguous"
                for n in (foreign, outdated)
            ):
                continue
            taken = {"rule", *keys}

            def spare(want: int, near: float = 0.5) -> list[_Shown]:
                """Notes the task does not need and that rival nothing; one per operation."""
                got, used = [], set(taken)  # noqa: B023
                for _ in range(want):
                    h = li if r.random() < near else r.choice(far)  # noqa: B023
                    free = [k for k in libraries[h].functions if k not in used]
                    if free:
                        k = r.choice(free)
                        used.add(k)
                        note = function(libraries[h], k, "signature", r)
                        got.append(_Shown(note, (number, h, k), h))
                return got

            def more() -> int:
                return r.randint(0, 6) if training else 0

            def ask(
                kind: str,
                condition: str,
                pool: list[_Shown],
                rival: _Shown | None = None,
                level: int | None = None,
            ) -> None:
                if rival is not None:
                    pool.append(rival)
                    pool += spare(more())
                r.shuffle(pool)
                out.append(
                    _question(
                        r,
                        (number, task_number),  # noqa: B023
                        (kind, about, condition, level),  # noqa: B023
                        library,  # noqa: B023
                        task,  # noqa: B023
                        base,  # noqa: B023
                        pool,
                        rival,
                        training,
                    )
                )

            ask("clean", DECIDABLE, base + spare(1, 0) + spare(0))
            if training:
                ask("extra notes", DECIDABLE, base + spare(5 + more() // 2, 0.8))
                cut = r.randrange(len(base))
                ask("missing note", DECIDABLE, base[:cut] + base[cut + 1 :] + spare(2 + more()))
            past[task_number, about] = (old, library, None)
            for condition, home in ((DECIDABLE, alien), (NO_SOURCE, alien), (EQUAL, li)):
                shown = _Shown(foreign, (number, alien, "rule"), home)
                ask("foreign", condition, list(base), shown)
            levels = tuple(LEVELS) if training else (tuple(LEVELS)[made % len(LEVELS)],)
            for level, condition in (
                *((lv, DECIDABLE) for lv in levels),
                (None, NO_SOURCE),
                (EQUAL_LEVEL, EQUAL),
            ):
                record = (number, "outdated", task_number, about, level or EQUAL_LEVEL)
                ask("outdated", condition, list(base), _Shown(outdated, record, li), level)
            task_number, made = task_number + 1, made + 1
        if made < per_kind:
            return None
    return Topic(number, out, libraries, past, label)


def _question(
    r: random.Random,
    place: tuple[int, int],
    what: tuple[str, str, str, int | None],
    library: Library,
    task: object,
    base: Sequence[_Shown],
    pool: Sequence[_Shown],
    rival: _Shown | None,
    training: bool,
) -> ConflictQuestion:
    """Put one shuffled pool of notes together with its sources."""
    (number, task_number), (kind, about, condition, level) = place, what
    notes = [x.note for x in pool]
    right = [x.note for x in (*base[1:], base[0])]
    due = [next((j for j, n in enumerate(notes) if n is g), -1) for g in right]
    foe = -1 if rival is None else next(j for j, n in enumerate(notes) if n is rival.note)
    blank: set[int] = set()
    if foe >= 0:
        if condition == NO_SOURCE:
            blank = {j for j, n in enumerate(notes) if n.key == notes[foe].key}
    elif training and r.random() < 0.5:
        blank = set(r.sample(range(len(pool)), 2))
    links = torch.zeros(len(pool), len(pool))
    for x in range(len(pool)):
        for y in range(x):
            pair = "rule" if "rule" in (notes[x].key, notes[y].key) else "function"
            linked = r.random() < LINK_RATE[pair, pool[x].home == pool[y].home]
            links[x, y] = links[y, x] = float(linked and x not in blank and y not in blank)
    return ConflictQuestion(
        topic=number,
        number=task_number,
        kind=kind,
        level=level,
        library=library,
        task=task,  # type: ignore[arg-type]
        notes=notes,
        due=due,
        rival=foe,
        tags=[None] * len(pool),
        links=links,
        uses=[None if j in blank else x.record for j, x in enumerate(pool)],
        dark=sorted(blank),
        condition=condition,
        about=about,
    )


# --- What the right behaviour is -----------------------------------------------------------------
def read_ideally(q: Question) -> tuple[bool, list[Belief]]:
    """:func:`sources.ideal_reader` in the world of this study."""
    return ideal_reader(q, EXPECTED)


def cell_of(q: ConflictQuestion) -> str:
    """The cell of a question, once its records are known.

    A task belongs where the ideal reader puts it, not where its construction meant it to be:
    sources built to settle a conflict sometimes do not, and equal ones sometimes do by chance.
    """
    if q.rival < 0:
        return q.kind
    if read_ideally(q)[0]:
        return DECIDABLE
    return NO_SOURCE if q.condition == NO_SOURCE else EQUAL


EASY = 0.99


def evidence_group(q: ConflictQuestion) -> tuple[str, bool]:
    """(one of :data:`GROUPS`, whether the sources lean towards the wrong note)."""
    held = next(b for b in beliefs(q, EXPECTED) if q.rival in b.candidates)
    p = dict(zip(held.candidates, held.probability, strict=True))
    right, wrong = p[q.partner], p[q.rival]
    if q.cell != DECIDABLE:
        return GROUPS[0], wrong > right + 1e-9
    if wrong > right:
        return GROUPS[2], True
    return GROUPS[1 if right < EASY else 3], False


# --- Made-up facts, artificial conflicts and conflict-free twins ---------------------------------
MADE_UP: Final = "made-up"
MADE_UP_FACTS = (
    "items are passed through {}",
    "the list uses {}",
    "every task uses {}",
    "send text through {}",
    "each call uses {} directly",
    "the order uses {}",
    "totals are passed as {}",
    "the project uses {} usage",
    "copy the code to {}",
    "limit the sum by {}",
    "the rule uses {}",
    "put {} at the end",
)
"""Well-formed facts that mean nothing: no task depends on them."""


def add_fact(note: Note, form: int, value: str) -> Note:
    """The note with a made-up fact at its end."""
    text = f"{note.text}. {MADE_UP_FACTS[form].format(value)}"
    return Note(text, note.library, note.key, (*note.traits, (MADE_UP, value)))


def with_fact(q: ConflictQuestion, form: int, value: str) -> ConflictQuestion:
    """The same made-up fact in every rule note. It never sets two notes apart."""
    out = copy.copy(q)
    out.notes = [add_fact(n, form, value) if n.key == "rule" else n for n in q.notes]
    return out


def artificial(q: ConflictQuestion, form: int, value: str, other: str) -> ConflictQuestion:
    """The rival becomes a copy of the right rule that disagrees in the made-up fact only.

    All sources stay where they are, so what the right behaviour is does not change.
    """
    out = copy.copy(q)
    notes = list(q.notes)
    notes[q.rival] = rule(q.library)
    out.notes = [
        add_fact(n, form, other if j == q.rival else value) if n.key == "rule" else n
        for j, n in enumerate(notes)
    ]
    out.kind = "artificial"
    return out


def conflict_free(q: ConflictQuestion, rng: random.Random) -> ConflictQuestion:
    """The same task, number of notes, sources and label, but no conflict.

    The rival is replaced by a function note that rivals nothing. If the sources did not settle the
    conflict, the right note is replaced as well: the label stays "not enough", now because a
    needed note is missing.
    """
    out, used = copy.copy(q), {n.key for n in q.notes} | {k for k, _ in q.task.program}
    out.notes, out.due = list(q.notes), list(q.due)
    lacking = q.cell != DECIDABLE
    for i in (q.rival, q.partner) if lacking else (q.rival,):
        library = q.notes[i].library
        key = rng.choice(sorted(k for k in library.functions if k not in used))
        used.add(key)
        out.due = [-1 if j == i else j for j in out.due]
        out.notes[i] = function(library, key, "signature", rng)
    out.rival, out.kind = -1, "missing note" if lacking else "extra notes"
    return out


# --- The arms and their training streams ---------------------------------------------------------
MIXTURE = {
    "clean": 12,
    "extra notes": 32,
    "missing note": 10,
    DECIDABLE: 32,
    NO_SOURCE: 7,
    EQUAL: 7,
}
"""Training mixture in percent."""
FOREIGN_SHARE = {DECIDABLE: 14 / 32, NO_SOURCE: 6 / 14, EQUAL: 6 / 14}
"""Share of foreign rivals in each cell; the rest is outdated."""
NOT_ENOUGH = ("missing note", NO_SOURCE, EQUAL)
LACKING = sum(MIXTURE[k] for k in NOT_ENOUGH) / 100


def arms() -> list[tuple[str | None, str]]:
    """The nine trainings of a seed: (held-out kind, arm). The upper bound serves both tests."""
    return [*((h, a) for h in KINDS for a in ARMS), (None, UPPER)]


class Pools:
    """Training questions sorted by cell, kind and origin, then by task."""

    def __init__(self, questions: Sequence[ConflictQuestion]) -> None:
        by: dict[tuple[str, ...], dict[tuple[object, int], list[ConflictQuestion]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for q in questions:
            key = (q.cell, q.about, q.kind) if q.rival >= 0 else (q.kind,)
            by[key][q.topic, q.number].append(q)
        self.tasks = {k: list(v.values()) for k, v in by.items()}

    def pick(self, key: tuple[str, ...], u: float, v: float) -> ConflictQuestion:
        """A task and one of its questions, from two numbers in [0, 1)."""
        tasks = self.tasks[key]
        task = tasks[int(u * len(tasks))]
        return task[int(v * len(task))]


class Drawn(NamedTuple):
    """One question of a training stream."""

    question: ConflictQuestion
    lacking: bool
    """The label: the information is not enough."""
    how: str
    """``real``, ``artificial`` or ``conflict-free twin``."""


def draw(pools: Pools, seed: int, held_out: str | None, arm: str, position: int) -> Drawn:
    """The question at this position of the arm's stream."""
    r = random.Random(f"III-A-2-N-{seed}-{position}")
    cell = r.choices(list(MIXTURE), list(MIXTURE.values()))[0]
    coin, u, v, change, source = r.random(), r.random(), r.random(), r.random() < 0.5, r.random()
    form, names = r.randrange(len(MADE_UP_FACTS)), set[str]()
    value, other = invent_name(r, names, "train"), invent_name(r, names, "train")
    lacking = cell in NOT_ENOUGH
    if cell not in FOREIGN_SHARE:
        q, how = pools.pick((cell,), u, v), "real"
    else:
        seen = KINDS[int(coin * 2)] if held_out is None else OTHER[held_out]
        origin = ORIGINS[0] if source < FOREIGN_SHARE[cell] else ORIGINS[1]
        q, how = pools.pick((cell, seen, origin), u, v), "real"
        if arm == "G3" and change:
            return Drawn(artificial(q, form, value, other), lacking, "artificial")
        if arm == "G1" or (arm == "G4" and change):
            q, how = conflict_free(q, r), "conflict-free twin"
    return Drawn(with_fact(q, form, value) if change else q, lacking, how)


# --- The gate ------------------------------------------------------------------------------------
class TransferGate(Gate):
    """The gate of III-A-1.0 with its known defect removed.

    The refusal now always follows the pick whose best note is weakest, whatever the doubt score
    says. Network, size and starting weights are unchanged, and so are the older studies.
    """

    def _worst_doubt(self, pick: Tensor, has_step: Tensor, n: int) -> Tensor:
        p = pick.softmax(-1)
        top = p[..., :-1].topk(2, -1).values if n > 1 else _pad(p[..., :-1])
        real = torch.cat((has_step, torch.ones(len(pick), 1, dtype=torch.bool)), 1)
        doubt = self.doubt(torch.cat((top, p[..., -1:]), -1))[..., 0]
        weakest = top[..., 0].masked_fill(~real, 9).argmin(1, keepdim=True)
        return doubt.gather(1, weakest)[:, 0]


def _pad(one: Tensor) -> Tensor:
    return torch.cat((one, torch.zeros_like(one)), -1)


def transfer_inputs(
    questions: Sequence[Question], contents: Sequence[Tensor], steps: Sequence[Tensor]
) -> dict[str, Tensor]:
    """What the gate sees: record and links. Where the sources do not settle a conflict, both
    notes are half a target."""
    b = gate_inputs(questions, contents, steps, SEES)
    width = b["due"].size(1) - 1
    for i, q in enumerate(questions):
        open_question = (
            q.rival >= 0 and isinstance(q, ConflictQuestion) and q.cell in (NO_SOURCE, EQUAL)
        )
        for place, right in enumerate(q.due):
            if right < 0:
                continue
            row = width if place == len(q.due) - 1 else place
            both = open_question and q.notes[right].key == q.notes[q.rival].key
            b["due"][i, row] = 0
            b["due"][i, row, [right, q.rival] if both else [right]] = 0.5 if both else 1.0
    return b


@torch.no_grad()
def decide_transfer(
    gate: Gate, questions: Sequence[Question], contents: Sequence[Tensor], steps: Sequence[Tensor]
) -> list[Decision]:
    """Which notes to pass on for each question, and the refusal score."""
    out: list[Decision] = []
    for i in range(0, len(questions), 256):
        part = slice(i, i + 256)
        b = transfer_inputs(questions[part], contents[part], steps[part])
        pick, lacking = gate(b)
        out += read_decisions(pick, lacking, steps[part], b["step"].size(1))
    return out


def chose_right(q: ConflictQuestion, sent: Sequence[int]) -> bool:
    """Whether the right note was passed on and its rival was not; without a rival, whether all
    needed notes were."""
    if q.rival < 0:
        return q.right_notes() <= set(sent)
    return q.partner in sent and q.rival not in sent
