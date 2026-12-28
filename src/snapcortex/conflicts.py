"""Notes that disagree: generating them, and finding the best answer they allow.

A task's class is never set by hand. :func:`verdict` enumerates every program that is consistent
with the notes:

========== ==================================================== ==============================
unique     all consistent programs are the same and correct     answer
ambiguous  a correct and a wrong program fit equally well       "not enough information"
incomplete a necessary note is missing                          "not enough information"
misleading the notes point to one program, and it is wrong      no reader can tell; reported apart
========== ==================================================== ==============================
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import product
from typing import Literal, NamedTuple

from . import _seeds
from .library import OPERATIONS, Library, Program, Task, make_library, make_task
from .notes import FORMATS, function_note, rule_note

KINDS = (
    "clean",
    "missing",
    "function-resolvable",
    "function-unresolvable",
    "rule-resolvable",
    "rule-unresolvable",
)
"""The six conditions every exam task is asked in."""

ARMS: dict[str, tuple[float, ...]] = {
    "C0": (75, 25, 0, 0, 0, 0),
    "C1": (37.5, 12.5, 18.75, 6.25, 18.75, 6.25),
    "C1-function": (37.5, 12.5, 37.5, 12.5, 0, 0),
    "C1-rule": (37.5, 12.5, 0, 0, 37.5, 12.5),
}
"""Training mixtures in percent. A quarter is unanswerable in every arm; half is in conflict in
every arm but ``C0``."""

VerdictClass = Literal["unique", "ambiguous", "incomplete", "misleading"]
Trait = str | bool


@dataclass(frozen=True)
class Note:
    """A note together with what a careful reader can take from it."""

    text: str
    library: Library = field(compare=False)
    key: str = field(compare=False)
    """``rule`` or an operation key."""
    traits: tuple[tuple[str, Trait], ...] = field(compare=False)
    """Facts about the library that the text gives away, such as ``("style", "chain")``."""


def rule(library: Library) -> Note:
    """The rule note of a library."""
    traits: dict[str, Trait] = {"style": library.style, "quirk": library.quirk}
    if library.style == "func":
        traits["order"] = library.number_first
    else:
        traits |= {"wrap": library.wrap, "out": library.out}
    return Note(rule_note(library), library, "rule", tuple(traits.items()))


def function(library: Library, key: str, fmt: str, rng: random.Random) -> Note:
    """A function note in one of the three formats."""
    traits: dict[str, Trait] = {}
    takes_number = OPERATIONS[key].takes_number
    if fmt != "name":
        traits["style"] = library.style
        if library.style == "func" and takes_number:
            traits["order"] = library.number_first
    if fmt == "example":
        if takes_number:
            traits["quirk"] = library.quirk
        if library.style == "chain":
            traits |= {"wrap": library.wrap, "out": library.out}
    return Note(function_note(library, key, fmt, rng), library, key, tuple(traits.items()))


def needed_traits(style: Trait, program: Program) -> list[str]:
    """What must be known to write ``program`` in a library of this style."""
    numbers = any(n is not None for _, n in program)
    if style == "chain":
        return ["style", "wrap", "out", *["quirk"] * numbers]
    return ["style", *["order", "quirk"] * numbers]


def written_form(
    traits: Mapping[str, Trait], names: Sequence[str], program: Program
) -> tuple[Trait, ...]:
    """Two readings with equal form produce the same code."""
    return (*names, *(traits[a] for a in needed_traits(traits["style"], program)))


class Verdict(NamedTuple):
    """Result of :func:`verdict`."""

    kind: VerdictClass
    programs: int
    """How many different programs fit the notes."""
    share: float
    """Chance that a guess among them is correct."""


INCOMPLETE = Verdict("incomplete", 0, 0.0)


def verdict(notes: Sequence[Note], library: Library, task: Task) -> Verdict:
    """What the best possible reader could conclude, assuming a project uses one library."""
    pools = [[n for n in notes if n.key == k] for k, _ in task.program]
    if any(not p for p in pools):
        return INCOMPLETE
    rules: Sequence[Note | None] = [n for n in notes if n.key == "rule"] or [None]
    names = [library.functions[k] for k, _ in task.program]
    right = written_form(dict(rule(library).traits), names, task.program)
    seen = set()
    for pick in product(rules, *pools):
        traits: dict[str, Trait] = {}
        fits = True
        for note in pick:
            for a, v in note.traits if note else ():
                fits &= traits.setdefault(a, v) == v
        if not fits:
            continue
        if "style" not in traits or any(
            a not in traits for a in needed_traits(traits["style"], task.program)
        ):
            return INCOMPLETE
        chosen = [n.library.functions[n.key] for n in pick[1:] if n]
        seen.add(written_form(traits, chosen, task.program))
    if not seen:
        return INCOMPLETE
    if right not in seen:
        return Verdict("misleading", len(seen), 0.0)
    return Verdict("unique" if len(seen) == 1 else "ambiguous", len(seen), 1 / len(seen))


def expected(kind: str) -> VerdictClass:
    """The verdict an example of this kind must have."""
    if kind == "missing":
        return "incomplete"
    return "ambiguous" if kind.endswith("-unresolvable") else "unique"


def makes_no_difference(note: Note, library: Library, task: Task) -> bool:
    """Whether a foreign rule happens to give the same program for this task."""
    if note.key != "rule" or note.library.style != library.style:
        return False
    theirs, ours = dict(note.traits), dict(rule(library).traits)
    return written_form(theirs, [], task.program) == written_form(ours, [], task.program)


# --- Training examples ---------------------------------------------------------------------------
@dataclass
class Example:
    """One training example."""

    notes: list[Note]
    library: Library
    task: Task
    kind: str

    @property
    def answerable(self) -> bool:
        """Whether the notes allow exactly one, correct program."""
        return expected(self.kind) == "unique"


_LENGTHS = (1, 2, 3, 3, 4, 5, 6, 7, 8)


def _rival(
    rng: random.Random, library: Library, task: Task, kind: str, base: list[Note]
) -> Note | None:
    """A foreign note that creates the wanted kind of conflict with the necessary notes."""
    harmless = (  # sometimes two rules say the same thing for this task
        kind == "rule-resolvable" and library.style == "func" and rng.random() < 0.4
    )
    for _ in range(80):
        other = make_library(rng, size=12)
        if kind.startswith("rule"):
            note = rule(other)
            if makes_no_difference(note, library, task) != harmless:
                continue
        else:
            shared = [k for k, _ in task.program if k in other.functions]
            if not shared:
                continue
            note = function(other, rng.choice(shared), "signature", rng)
        if verdict([*base, note], library, task).kind == expected(kind):
            return note
    return None


def _make(seed: str, kind: str, longest: int) -> Example | None:
    """Everything shared between kinds comes from ``shared``; only the conflict from ``own``."""
    shared = random.Random(f"{seed}-{_seeds.SHARED}")
    own = random.Random(f"{seed}-{_seeds.CONFLICT_KIND[kind]}")
    while True:
        library = make_library(shared, size=12)
        lengths = [x for x in _LENGTHS if x <= longest]
        task = make_task(shared, library, shared.choice(lengths))
        if any(n is not None for _, n in task.program):
            break  # without a number, a rule conflict could never be unresolvable
    other = make_library(shared, size=10)

    def fmt() -> str:
        return "signature" if shared.random() < 0.7 else shared.choice(FORMATS)

    keys = [k for k, _ in task.program]
    need = [(library, k, fmt()) for k in keys]
    rest = [(library, k, fmt()) for k in library.functions if k not in keys]
    calm = [(other, k, fmt()) for k in sorted(other.functions) if k not in keys]
    if not calm:
        return None
    spare, extra = calm.pop(), []
    for _ in range(max(1, shared.randint(6, 14) - 1 - len(need))):
        pool = rest if rest and (shared.random() < 0.7 or not calm) else calm
        if pool:
            extra.append(pool.pop(shared.randrange(len(pool))))
    if not extra:
        return None
    if kind.endswith("-unresolvable"):  # an example could give the rule away
        need, extra = (
            [(a, k, "signature" if f == "example" else f) for a, k, f in x] for x in (need, extra)
        )
    notes = [rule(library)] + [function(*x, shared) for x in need]
    more = [function(*x, shared) for x in extra]
    if kind == "missing":
        notes.pop(own.randrange(len(notes)))
        more.append(function(*spare, own))
    elif kind != "clean":
        rival = _rival(own, library, task, kind, notes)
        if rival is None:
            return None
        more[0] = rival
    notes += more
    own.shuffle(notes)
    if verdict(notes, library, task).kind != expected(kind):
        return None
    return Example(notes, library, task, kind)


def sample(seed: str | int, arm: str, longest: int = 8) -> Example | None:
    """One training example, or ``None`` if this seed cannot be used.

    Task and common notes depend on ``seed`` alone; the arm only picks the kind. A seed that does
    not support all six kinds is skipped in every arm, so all arms see the same tasks in the same
    order.
    """
    made = {k: _make(str(seed), k, longest) for k in KINDS}
    if None in made.values():
        return None
    pick = random.Random(f"{seed}-{_seeds.KIND}").choices(KINDS, ARMS[arm])[0]
    return made[pick]


# --- Exam ----------------------------------------------------------------------------------------
@dataclass
class ExamTask:
    """One task and its notes in every condition; all conditions have equally many notes."""

    library: Library
    task: Task
    conditions: dict[str, list[Note]]


def exam_topic(topic: int, tasks: int = 20, n_libraries: int = 8, steps: int = 3) -> list[ExamTask]:
    """A new topic, never seen in training, with each task asked in all six conditions."""
    r = random.Random(f"{_seeds.EXAM}-{topic}")
    libraries = [make_library(r, "test", 14) for _ in range(n_libraries)]
    out: list[ExamTask] = []
    for _ in range(4000):
        if len(out) == tasks:
            break
        library = r.choice(libraries)
        task = make_task(r, library, steps)
        if all(n is None for _, n in task.program):
            continue
        keys = [k for k, _ in task.program]
        others = [o for o in libraries if o is not library]
        base = [rule(library)] + [function(library, k, "signature", r) for k in keys]
        calm = [
            function(o, k, "signature", r) for o in others for k in o.functions if k not in keys
        ]
        foreign = {
            "rule": [rule(o) for o in others],
            "function": [
                function(o, k, "signature", r) for o in others for k in o.functions if k in keys
            ],
        }
        q = {"clean": [*base, r.choice(calm)]}
        i = r.randrange(len(base))
        q["missing"] = base[:i] + base[i + 1 :] + r.sample(calm, 2)
        for what, pool in foreign.items():
            r.shuffle(pool)
            for end, goal in (("resolvable", "unique"), ("unresolvable", "ambiguous")):
                for x in pool:
                    if verdict([*base, x], library, task).kind == goal and not (
                        goal == "unique" and makes_no_difference(x, library, task)
                    ):
                        q[f"{what}-{end}"] = [*base, x]
                        break
        if len(q) < len(KINDS):
            continue
        same = next((x for x in foreign["rule"] if makes_no_difference(x, library, task)), None)
        if same is not None:
            q["rule-irrelevant"] = [*base, same]
        for notes in q.values():
            r.shuffle(notes)
        out.append(ExamTask(library, task, q))
    return out


Refusal = Literal["refuse"]


def shortcuts(notes: Sequence[Note], library: Library, task: Task) -> dict[str, float | Refusal]:
    """What readers that do not understand would do: refuse, or be right with this probability."""
    rules = [n for n in notes if n.key == "rule"]
    pools = [[n for n in notes if n.key == k] for k, _ in task.program]
    clash = len(rules) > 1 or any(len(p) > 1 for p in pools)
    short = not rules or any(not p for p in pools)

    def first() -> float:
        if short:
            return 0.0
        names = [p[0].library.functions[p[0].key] for p in pools]
        ours = [library.functions[k] for k, _ in task.program]
        got = written_form(dict(rules[0].traits), names, task.program)
        return float(got == written_form(dict(rule(library).traits), ours, task.program))

    best = verdict(notes, library, task)
    return {
        "always answer with the first note": first(),
        "refuse on any conflict": "refuse" if clash or short else first(),
        "always refuse": "refuse",
        "best reader": "refuse" if best.kind in ("ambiguous", "incomplete") else best.share,
    }
