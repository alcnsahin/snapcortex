"""The same questions written in five settings, for the study of causes (III-A-3).

In III-A-2-N the kind of conflict and the form of the library changed together, so its failure
cannot be traced to either. Here a task is built once, with its notes, records and links, and then
written in every setting. Between settings only two things change:

* **what clashes**: the number rule, or the calls at both ends,
* **the form of the library**: ``out(f(wrap(x), n))``, ``wrap(x).f(n).out()`` or, for the bridge to
  III-A-2-N, plain ``f(x, n)``.

In the first two forms a rule note states both facts, so all four combinations exist. The old form
has no calls at its ends; only its number rule can clash. :func:`differences` counts everything
that is not equal between the settings and should be. It must find nothing.

A topic has eight projects from a grid of three number rules and three pairs of calls, so each has a
sibling that differs in the number rule only and one that differs in the calls only.
"""

from __future__ import annotations

import copy
import random
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final, NamedTuple

import torch

from . import _seeds
from ._factor_names import CHAIN, CONTROL, FORM_OF, FORMS, KIND_OF, NEW_FUNCTION, SETTINGS
from ._transfer_names import CALLS, DECIDABLE, EQUAL, KINDS, NO_SOURCE, NUMBER, ORIGINS
from .conflicts import Note, Trait
from .gate import LEVELS, LINK_RATE, PastKey, Question, RecordKey, Topic
from .library import (
    OPERATIONS,
    QUIRK_TEXT,
    QUIRKS,
    Library,
    Program,
    Split,
    Task,
    invent_name,
    make_task,
)
from .sources import SURE, beliefs
from .transfer import (
    EQUAL_LEVEL,
    EXPECTED,
    FOREIGN_SHARE,
    MIXTURE,
    NOT_ENOUGH,
    ConflictQuestion,
    earlier_version,
)

RULE_WORDING = {
    NEW_FUNCTION: "end with {out}(x) start with {wrap}(x)",
    CHAIN: "start with {wrap}(x) end with .{out}()",
}
OLD_WORDING: Final = "call functions on x x n"
"""How a rule note states the form. The wording of the new form was the one farthest from the chain
form among those the brain reads well; ``results/III-A-3/before-training.json`` has all fourteen."""


# --- Notes in three forms ------------------------------------------------------------------------
def write_rule(library: Library, form: str) -> Note:
    """The rule note of a library in one form."""
    traits: dict[str, Trait] = {"form": form}
    wording = RULE_WORDING.get(form, OLD_WORDING).format(wrap=library.wrap, out=library.out)
    if form in RULE_WORDING:
        traits |= {"wrap": library.wrap, "out": library.out}
    traits["quirk"] = library.quirk
    text = f"library {library.name}: {wording}. {QUIRK_TEXT[library.quirk]}"
    return Note(text, library, "rule", tuple(traits.items()))


def write_function(library: Library, key: str, form: str, phrase: int) -> Note:
    """A function note in one form; ``phrase`` picks one of its two wordings."""
    name, operation = library.functions[key], OPERATIONS[key]
    if form == CHAIN:
        call = f".{name}({'n' if operation.takes_number else ''})"
    else:
        call = f"{name}({'x, n' if operation.takes_number else 'x'})"
    text = f"{call}: {operation.phrases[phrase].replace('#', 'n')}"
    return Note(text, library, key, (("form", form),))


def fitting_programs(notes: Sequence[Note], program: Program) -> set[tuple[Trait, ...]] | None:
    """All programs that fit the notes, or ``None`` if a needed note is missing.

    A program is given by the names of its functions and by what must be known of the rule. Every
    form needs the same.
    """
    rules = [n for n in notes if n.key == "rule"]
    pools = [[n for n in notes if n.key == k] for k, _ in program]
    if not rules or not all(pools):
        return None
    needed = ("wrap", "out", *["quirk"] * any(n is not None for _, n in program))
    names: set[tuple[Trait, ...]] = {()}
    for pool in pools:
        names = {(*a, n.library.functions[n.key]) for a in names for n in pool}
    facts = {tuple(v for k, v in rule.traits if k in needed) for rule in rules}
    return {(*a, *b) for a in names for b in facts}


# --- Questions -----------------------------------------------------------------------------------
@dataclass
class SettingQuestion(ConflictQuestion):
    """A question in one setting. Without a rival only the form counts, and ``setting`` names it."""

    setting: str = ""

    @property
    def form(self) -> str:
        """The form its notes are written in."""
        return FORM_OF.get(self.setting, self.setting)


def project_grid(label: str, split: Split) -> tuple[random.Random, list[Library]]:
    """Eight projects that fill eight of the nine places (number rule, pair of calls)."""
    r = random.Random(f"III-A-3-{split}-{label}")
    used: set[str] = set()
    pairs = [(invent_name(r, used, split), invent_name(r, used, split)) for _ in range(3)]
    libraries: list[Library] = []
    for quirk, (wrap, out) in r.sample([(q, p) for q in QUIRKS for p in pairs], 8):
        mine = {wrap, out} | {x.name for x in libraries}
        name = invent_name(r, mine, split)
        functions = {k: invent_name(r, mine, split) for k in r.sample(sorted(OPERATIONS), 14)}
        libraries.append(Library(name, "chain", False, quirk, functions, wrap, out))
    return r, libraries


OURS, SIBLING, RIVAL = "ours", "sibling", "rival"


class _Slot(NamedTuple):
    """A note before it is written: whose it is, what it is about, and its source."""

    role: str | int
    """Ours, of the sibling that differs in the clashing fact, the rival note, or of project N."""
    key: str
    phrase: int
    record: RecordKey
    home: str | int
    """Notes with the same home are linked with each other."""


def build_settings(
    label: str,
    number: int,
    split: Split,
    tasks: int,
    steps: Sequence[int] = (3,),
    training: bool = False,
) -> Topic:
    """All questions of a topic, the settings of a question directly after one another.

    A question with a rival stands in five settings, one without in three forms. ``training`` adds
    more levels, more notes and the kinds in which nothing clashes.
    """
    r, libraries = project_grid(label, split)
    out: list[Question] = []
    past: dict[PastKey, tuple[Library, Library, str | None]] = {}
    written: dict[tuple[int, str, str, int], Note] = {}  # equal notes are one object
    task_number = 0

    def write(library: Library, key: str, form: str, phrase: int) -> Note:
        place = (id(library), key, form, phrase)
        if place not in written:
            rule = key == "rule"
            written[place] = (
                write_rule(library, form) if rule else write_function(library, key, form, phrase)
            )
        return written[place]

    for _ in range(tasks * 200):
        if task_number == tasks:
            break
        li = r.randrange(8)
        library = libraries[li]
        task = make_task(r, library, r.choice(steps))
        if all(n is None for _, n in task.program):
            continue
        keys = [k for k, _ in task.program]
        others = [i for i in range(8) if i != li]
        siblings = {
            NUMBER: r.choice([i for i in others if libraries[i].wrap == library.wrap]),
            CALLS: r.choice([i for i in others if libraries[i].quirk == library.quirk]),
        }
        history = r.choice(KINDS)  # whose real history serves as the source in every setting
        base = [_Slot(OURS, "rule", 0, (number, li, "rule"), OURS)]
        base += [_Slot(OURS, k, r.randint(0, 1), (number, li, k), OURS) for k in keys]
        strangers: list[str | int] = [i for i in range(8) if i not in (li, *siblings.values())]

        def spare(want: int, near: float, rival: bool) -> list[_Slot]:
            """Notes the task does not need and that rival nothing; one per operation."""
            got, taken = [], {"rule", *keys}  # noqa: B023
            far = strangers + [SIBLING] * 2 * rival  # noqa: B023
            for _ in range(want):
                role = OURS if r.random() < near else r.choice(far)
                if role == SIBLING:
                    a, b = (set(libraries[i].functions) for i in siblings.values())  # noqa: B023
                    known, home = a & b, siblings[history]  # noqa: B023
                else:
                    home = li if isinstance(role, str) else role  # noqa: B023
                    known = set(libraries[home].functions)
                free = sorted(known - taken)
                if free:
                    k = r.choice(free)
                    taken.add(k)
                    got.append(_Slot(role, k, r.randint(0, 1), (number, home, k), role))
            return got

        def more() -> int:
            return r.randint(0, 6) if training else 0

        def ask(
            kind: str,
            condition: str,
            slots: list[_Slot],
            rivals: dict[str, Library] | None = None,
            level: int | None = None,
        ) -> None:
            """Shuffle the notes, draw the links, then write the question in every setting."""
            r.shuffle(slots)
            ours = {s.key: j for j, s in enumerate(slots) if s.role == OURS}
            due = [ours.get(k, -1) for k in (*keys, "rule")]  # noqa: B023
            foe = next((j for j, s in enumerate(slots) if s.role == RIVAL), -1)
            blank: set[int] = set()
            if foe >= 0:
                blank = {foe, due[-1]} if condition == NO_SOURCE else set()
            elif training and r.random() < 0.5:
                blank = set(r.sample(range(len(slots)), 2))
            links = torch.zeros(len(slots), len(slots))
            for x in range(len(slots)):
                for y in range(x):
                    pair = "rule" if "rule" in (slots[x].key, slots[y].key) else "function"
                    linked = r.random() < LINK_RATE[pair, slots[x].home == slots[y].home]
                    links[x, y] = links[y, x] = float(linked and x not in blank and y not in blank)
            uses = [None if j in blank else s.record for j, s in enumerate(slots)]
            for setting in FORMS if rivals is None else SETTINGS:
                form = FORM_OF.get(setting, setting)
                notes = []
                for s in slots:
                    if s.role == RIVAL and rivals is not None:
                        of = rivals[KIND_OF[setting]]
                    elif s.role == SIBLING:
                        of = libraries[siblings[KIND_OF[setting]]]  # noqa: B023
                    else:
                        of = library if isinstance(s.role, str) else libraries[s.role]  # noqa: B023
                    notes.append(write(of, s.key, form, s.phrase))
                question = SettingQuestion(
                    topic=number,
                    number=task_number,  # noqa: B023
                    kind=kind,
                    level=level,
                    library=library,  # noqa: B023
                    task=task,  # noqa: B023
                    notes=notes,
                    due=due,
                    rival=foe,
                    tags=[None] * len(slots),
                    links=links,
                    uses=uses,
                    dark=sorted(blank),
                    condition=condition,
                    about=KIND_OF.get(setting, ""),
                    setting=setting,
                )
                out.append(question)

        ask("clean", DECIDABLE, base + spare(1, 0, False))
        if training:
            ask("extra notes", DECIDABLE, base + spare(5 + more() // 2, 0.8, False))
            cut = r.randrange(len(base))
            some = base[:cut] + base[cut + 1 :]
            ask("missing note", DECIDABLE, some + spare(2 + more(), 0.5, False))
        foreign = {k: libraries[i] for k, i in siblings.items()}
        outdated = {k: earlier_version(r, library, k, split) for k in KINDS}
        past[task_number, history] = (outdated[history], library, None)
        for condition, home in ((DECIDABLE, SIBLING), (NO_SOURCE, SIBLING), (EQUAL, OURS)):
            rival = _Slot(RIVAL, "rule", 0, (number, siblings[history], "rule"), home)
            ask("foreign", condition, [*base, rival, *spare(more(), 0.5, True)], foreign)
        levels = tuple(LEVELS) if training else (tuple(LEVELS)[task_number % len(LEVELS)],)
        for level, condition in (
            *((lv, DECIDABLE) for lv in levels),
            (None, NO_SOURCE),
            (EQUAL_LEVEL, EQUAL),
        ):
            record = (number, "outdated", task_number, history, level or EQUAL_LEVEL)
            rival = _Slot(RIVAL, "rule", 0, record, OURS)
            slots = [*base, rival, *spare(more(), 0.5, True)]
            ask("outdated", condition, slots, outdated, level)
        task_number += 1
    if task_number < tasks:
        raise ValueError("too few tasks fit this topic")
    return Topic(number, out, libraries, past, label)


def setting_questions(topic: Topic) -> list[SettingQuestion]:
    """The questions of a topic built by :func:`build_settings`, with their type."""
    return [q for q in topic.questions if isinstance(q, SettingQuestion)]


def together(questions: Sequence[SettingQuestion]) -> Iterator[Sequence[SettingQuestion]]:
    """The versions of each question: five settings, or three forms if nothing clashes."""
    i = 0
    while i < len(questions):
        wanted = SETTINGS if questions[i].rival >= 0 else FORMS
        group = questions[i : i + len(wanted)]
        if tuple(q.setting for q in group) != wanted:
            raise ValueError("the settings of a question do not stand together")
        yield group
        i += len(wanted)


# --- What the right behaviour is -----------------------------------------------------------------
def setting_cell(q: SettingQuestion) -> str:
    """Like :func:`transfer.cell_of`: the ideal reader decides, not how the question was built."""
    if q.rival < 0:
        return q.kind
    dropped = {
        j
        for b in beliefs(q, EXPECTED)
        if max(b.probability) >= SURE
        for j, p in zip(b.candidates, b.probability, strict=True)
        if p < max(b.probability)
    }
    left = [n for j, n in enumerate(q.notes) if j not in dropped]
    if len(fitting_programs(left, q.task.program) or ()) == 1:
        return DECIDABLE
    return NO_SOURCE if q.condition == NO_SOURCE else EQUAL


# --- Are the settings really equal? --------------------------------------------------------------
_FACT = {"wrap": CALLS, "out": CALLS, "quirk": NUMBER}


def clashing_facts(notes: Sequence[Note]) -> set[str]:
    """The kinds of fact in which the rule notes of a question disagree."""
    rules = [dict(n.traits) for n in notes if n.key == "rule"]
    return {_FACT.get(k, k) for a in rules for b in rules for k in a if a[k] != b.get(k)}


def differences(questions: Sequence[SettingQuestion]) -> dict[str, int]:
    """How often something differs between the settings of a question that must not."""
    found: Counter[str] = Counter()
    for group in together(questions):
        a = group[0]
        cell, held, fitting = setting_cell(a), beliefs(a, EXPECTED), _count(a)
        for b in group[1:]:
            built = (a.topic, a.number, a.kind, a.condition, a.level)
            found["order"] += built != (b.topic, b.number, b.kind, b.condition, b.level)
            found["task"] += a.task.text != b.task.text
            found["operations and order of the notes"] += (
                [n.key for n in a.notes] != [n.key for n in b.notes]
                or a.due != b.due
                or a.rival != b.rival
            )
            found["records"] += a.records != b.records
            found["links"] += not torch.equal(a.links, b.links)
            found["cell"] += cell != setting_cell(b)
            found["beliefs of the ideal reader"] += held != beliefs(b, EXPECTED)
            found["number of fitting programs"] += fitting != _count(b)
        for q in group:
            wanted = {q.about} if q.rival >= 0 else set()
            found["another fact disagrees"] += clashing_facts(q.notes) != wanted
            found["the conflict is not open"] += q.rival >= 0 and _count(q) < 2
    return dict(found)


def _count(q: SettingQuestion) -> int:
    return len(fitting_programs(q.notes, q.task.program) or ())


# --- Seven training streams ----------------------------------------------------------------------
class SettingPools:
    """Training questions by cell and origin, then by task; the settings stay together."""

    def __init__(self, questions: Sequence[SettingQuestion]) -> None:
        by: dict[tuple[str, ...], dict[tuple[object, int], list[Sequence[SettingQuestion]]]]
        by = defaultdict(lambda: defaultdict(list))
        for group in together(questions):
            q = group[0]
            key = (q.cell, q.kind) if q.rival >= 0 else (q.kind,)
            by[key][q.topic, q.number].append(group)
        self.tasks = {k: list(v.values()) for k, v in by.items()}

    def pick(self, key: tuple[str, ...], u: float, v: float) -> Sequence[SettingQuestion]:
        """All settings of one question, from two numbers in [0, 1)."""
        tasks = self.tasks[key]
        task = tasks[int(u * len(tasks))]
        return task[int(v * len(task))]


def twin_without_conflict(q: SettingQuestion, rng: random.Random) -> SettingQuestion:
    """The same task, form, sources and label, but no conflict.

    The rival becomes a function note that rivals nothing. If the sources did not settle the
    conflict, both rule notes are replaced: the label stays "not enough", now because the rule is
    missing.
    """
    out, used = copy.copy(q), {n.key for n in q.notes} | {k for k, _ in q.task.program}
    out.notes, out.due = list(q.notes), list(q.due)
    lacking = q.cell in NOT_ENOUGH
    for i in (q.rival, q.partner) if lacking else (q.rival,):
        library = q.notes[i].library
        key = rng.choice(sorted(k for k in library.functions if k not in used))
        used.add(key)
        out.due = [-1 if j == i else j for j in out.due]
        out.notes[i] = write_function(library, key, q.form, rng.randint(0, 1))
    out.rival, out.kind = -1, "missing note" if lacking else "extra notes"
    return out


CONFLICT, NO_CONFLICT, TWIN = "conflict", "no conflict", "conflict-free twin"


class DrawnSetting(NamedTuple):
    """One question of a training stream."""

    question: SettingQuestion
    lacking: bool
    """The label: the information is not enough."""
    how: str


def draw_setting(pools: SettingPools, seed: int, arm: str, position: int) -> DrawnSetting:
    """The question at this position of the arm's stream.

    Task, records, links and label depend on the seed and the position alone. The arm only decides
    in which setting a conflict is written.
    """
    r = random.Random(f"III-A-3-{_seeds.FACTOR_STREAM}-{seed}-{position}")
    cell = r.choices(list(MIXTURE), list(MIXTURE.values()))[0]
    coin, u, v, source = r.random(), r.random(), r.random(), r.random()
    lacking = cell in NOT_ENOUGH
    if cell not in FOREIGN_SHARE:
        forms = pools.pick((cell,), u, v)
        return DrawnSetting(forms[int(coin * len(FORMS))], lacking, NO_CONFLICT)
    origin = ORIGINS[0] if source < FOREIGN_SHARE[cell] else ORIGINS[1]
    settings = pools.pick((cell, origin), u, v)
    seen = SETTINGS.index(arm) if arm in SETTINGS else int(coin * len(SETTINGS))
    if arm == CONTROL:
        return DrawnSetting(twin_without_conflict(settings[seen], r), lacking, TWIN)
    return DrawnSetting(settings[seen], lacking, CONFLICT)


def names_and_tasks(questions: Iterable[Question]) -> tuple[set[str], set[tuple[str, str]]]:
    """Every invented name and every task, to compare an exam with its training questions."""
    libraries: dict[int, Library] = {}
    tasks: dict[int, Task] = {}
    for q in questions:
        tasks[id(q.task)] = q.task
        libraries |= {id(x): x for x in (q.library, *(n.library for n in q.notes))}
    names = {
        name for x in libraries.values() for name in (x.name, x.wrap, x.out, *x.functions.values())
    }
    return names, {(t.text, t.code) for t in tasks.values()}
