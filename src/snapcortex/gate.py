"""The gatekeeper: a small network that decides which recalled notes reach the brain.

The brain can tell that two notes clash, but it cannot see where they came from. The gatekeeper can
look at up to three *sources* for every note:

* **tag**: whether the note is known to belong to this project,
* **record**: how many of the note's last 12 uses led to working code,
* **links**: which notes were experienced together.

For each step, and for the rule, it picks one note; it can also say that the information is not
enough. It never changes a note.

The exam questions are built so that every source matters somewhere. A *foreign* note comes from
another library, so links or a tag expose it. An *outdated* note comes from an earlier version of
the same library, so only its record exposes it. Records are not numbers written on a note: the
brain really solves the tasks in which the note was used, the code is run, and successes counted.
"""

from __future__ import annotations

import copy
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from . import _seeds
from .brain import Brain, pad
from .codec import Codecs
from .coder import AbstainingCoder, prompt_ids
from .conflicts import Note, function, makes_no_difference, rule, verdict
from .library import (
    QUIRKS,
    Library,
    Split,
    Task,
    cues,
    execute,
    invent_name,
    make_library,
    make_task,
)
from .tokenizer import encode

USES = 12
"""Length of a record: a note's last 12 uses."""

LEVELS: dict[int, float] = {5: 0.06, 30: 0.35, 50: 0.59}
"""Target success of an outdated note in percent -> share of its uses before the change."""

LINK_RATE: dict[tuple[str, bool], float] = {
    ("rule", True): 0.960,
    ("rule", False): 0.005,
    ("function", True): 0.896,
    ("function", False): 0.013,
}
"""(kind of pair, same library) -> how often two notes are linked. Measured in the 24 packs."""

CONFLICTS = ("rule", "function")
RULE_BITS, FUNCTION_BITS = 384, 64
"""Code length at which the brain reads rule notes and function notes in the exams."""

Level = int | str | None
Record = tuple[int, int]
"""(successes, uses)."""
RecordKey = tuple[object, ...]


@dataclass
class Question:
    """A task, the notes recalled for it, and what is known about each note's source."""

    topic: object
    number: int
    kind: str
    """``clean``, ``surplus``, ``missing``, or ``<resolvable|foreign|outdated> <rule|function>``."""
    level: Level
    """Success level of an outdated note, ``present`` or ``absent`` for sources, or ``None``."""
    library: Library
    task: Task
    notes: list[Note]
    due: list[int]
    """Position of the right note for each step and, last, for the rule; -1 if it is missing."""
    rival: int
    """Position of the conflicting note, or -1."""
    tags: list[int | None]
    """1: this project, 0: another project, ``None``: unknown."""
    links: Tensor
    uses: list[RecordKey | None]
    """Key of each note's record, or ``None`` if its source is unknown."""
    records: list[Record | None] = field(default_factory=list)
    dark: list[int] = field(default_factory=list)
    """Notes whose links are unknown (used by :mod:`snapcortex.sources`)."""
    state: Tensor | None = None
    """The brain's own first inner state for all notes, and its raw "lacking" score."""
    condition: str = ""
    """Name of the source condition in the missing-source study."""
    content: Tensor | None = None
    """Contents as stored in a pack (natural questions only)."""
    complete: bool | None = None
    """Natural questions only: whether every necessary note was recalled."""

    def right_notes(self) -> set[int]:
        """Positions of the necessary notes that are present."""
        return {j for j in self.due if j >= 0}


def outdated_version(
    rng: random.Random, library: Library, split: Split, key: str | None
) -> Library:
    """The same library before a change: another number rule, other start and end calls, or
    (with ``key``) another name for one function."""
    old = copy.copy(library)
    old.functions, old._namespace = dict(library.functions), {}
    used = {*library.functions.values(), library.wrap, library.out, library.name}
    if key is not None:
        old.functions[key] = invent_name(rng, used, split)
    elif library.style == "chain" and rng.random() < 0.5:
        old.wrap, old.out = invent_name(rng, used, split), invent_name(rng, used, split)
    else:
        old.quirk = rng.choice([q for q in QUIRKS if q != library.quirk])
    return old


PastKey = tuple[int, str]
"""(question number, kind of conflict)."""


@dataclass
class Topic:
    """The questions of one topic and what is needed to earn the records of its notes."""

    number: int
    questions: list[Question]
    libraries: list[Library]
    past: dict[PastKey, tuple[Library, Library, str | None]]
    """Outdated notes: (old version, current version, renamed operation)."""
    label: str | None = None
    """What the topic's random streams are seeded with, if not its number."""


_Candidate = tuple[Note, tuple[object, ...]]


def build_topic(
    topic: int,
    split: Split = "test",
    tasks: int = 20,
    steps: Sequence[int] = (3,),
    extra: bool = False,
    blanks: bool = True,
) -> Topic:
    """Build the questions of a topic: every task is asked in 17 conditions.

    ``extra`` adds a random number of other notes (training). ``blanks=False`` leaves every source
    in place, for studies that hide sources themselves.
    """
    r = random.Random(f"III-A-{split}-{topic}")
    libraries = [make_library(r, split, 14) for _ in range(8)]
    out: list[Question] = []
    past: dict[PastKey, tuple[Library, Library, str | None]] = {}
    number = 0
    for _ in range(tasks * 60):
        if number == tasks:
            break
        li = r.randrange(len(libraries))
        library = libraries[li]
        task = make_task(r, library, r.choice(steps))
        keys = [k for k, _ in task.program]
        if all(n is None for _, n in task.program):
            continue

        def note(i: int, key: str) -> _Candidate:
            return function(libraries[i], key, "signature", r), (i, key)

        base: list[_Candidate] = [(rule(library), (li, "rule")), *(note(li, k) for k in keys)]
        needed = [n for n, _ in base]
        near = [note(li, k) for k in library.functions if k not in keys]
        others = [i for i in range(len(libraries)) if i != li]
        far = [note(i, k) for i in others for k in libraries[i].functions if k not in keys]
        foreign: dict[str, list[_Candidate]] = {
            "rule": [(rule(libraries[i]), (i, "rule")) for i in others],
            "function": [note(i, k) for i in others for k in libraries[i].functions if k in keys],
        }
        rivals: dict[tuple[str, str], _Candidate | None] = {}
        for what in CONFLICTS:
            r.shuffle(foreign[what])
            for name, goal in (("resolvable", "unique"), ("foreign", "ambiguous")):
                rivals[name, what] = next(
                    (
                        x
                        for x in foreign[what]
                        if verdict([*needed, x[0]], library, task).kind == goal
                        and not (goal == "unique" and makes_no_difference(x[0], library, task))
                    ),
                    None,
                )
            rivals["outdated", what] = None
            for _ in range(8):
                key = r.choice(keys)
                old = outdated_version(r, library, split, key if what == "function" else None)
                n = rule(old) if what == "rule" else function(old, key, "signature", r)
                if (
                    n.text not in {m.text for m in needed}
                    and verdict([*needed, n], library, task).kind == "ambiguous"
                ):
                    rivals["outdated", what] = (n, ("outdated", number, what))
                    past[number, what] = (old, library, key if what == "function" else None)
                    break
        if None in rivals.values():
            continue
        r.shuffle(near)
        r.shuffle(far)

        i = r.randrange(len(base))
        fill = [*far, *near] if extra else far
        jobs: list[tuple[str, Level, list[_Candidate], _Candidate | None]] = [
            ("clean", None, base + far[:1], None),
            ("surplus", None, base + near[:5], None),
            ("missing", None, base[:i] + base[i + 1 :] + fill[:2], None),
        ]

        clashes: list[tuple[str, str, Level]] = [("resolvable", w, "absent") for w in CONFLICTS]
        for what in CONFLICTS:
            old_levels: list[Level] = [*LEVELS, "absent"]
            clashes += [("foreign", what, x) for x in ("present", "absent")]
            clashes += [("outdated", what, x) for x in old_levels]
        for name, what, level in clashes:
            rival = rivals[name, what]
            assert rival is not None
            jobs.append((f"{name} {what}", level, [*base, rival], rival))

        for kind, level, pool, rival in jobs:
            if extra:
                more = [r.choice((near, far))[r.randrange(8)] for _ in range(r.randint(0, 6))]
                pool = pool + [x for x in more if x not in pool]
            pool = list(dict.fromkeys(pool))
            r.shuffle(pool)
            out.append(
                _question(
                    r, topic, number, kind, level, library, li, task, base, pool, rival, blanks
                )
            )
        number += 1
    return Topic(topic, out, libraries, past)


def _question(
    r: random.Random,
    topic: int,
    number: int,
    kind: str,
    level: Level,
    library: Library,
    li: int,
    task: Task,
    base: list[_Candidate],
    pool: list[_Candidate],
    rival: _Candidate | None,
    blanks: bool,
) -> Question:
    """Put one shuffled pool of notes together with its sources."""
    right = base[1:] + base[:1]
    due = [next((j for j, (n, _) in enumerate(pool) if n is g), -1) for g, _ in right]
    foe = -1 if rival is None else pool.index(rival)
    same_job = {j for j in due if j >= 0 and pool[j][0].key == pool[foe][0].key}
    pair = {foe, *same_job} if foe >= 0 else set()
    blank: set[int] = set()
    if blanks:
        if level == "absent":
            blank = pair
        elif foe < 0 and r.random() >= 0.5:
            blank = set(r.sample(range(len(pool)), 2))
    outdated = [u[0] == "outdated" for _, u in pool]
    ours = [n.library is library or old for (n, _), old in zip(pool, outdated, strict=True)]
    home = [li if old else u[0] for (_, u), old in zip(pool, outdated, strict=True)]
    links = torch.zeros(len(pool), len(pool))
    for x in range(len(pool)):
        for y in range(x):
            kind_of_pair = "rule" if "rule" in (pool[x][0].key, pool[y][0].key) else "function"
            linked = r.random() < LINK_RATE[kind_of_pair, home[x] == home[y]]
            links[x, y] = links[y, x] = float(linked and x not in blank and y not in blank)
    uses: list[RecordKey | None] = [
        None if j in blank else (topic, *u, *((level,) if old else ()))
        for j, ((_, u), old) in enumerate(zip(pool, outdated, strict=True))
    ]
    tags = [None if j in blank else int(o) for j, o in enumerate(ours)]
    notes = [n for n, _ in pool]
    return Question(topic, number, kind, level, library, task, notes, due, foe, tags, links, uses)


# --- Reading notes and earning records -----------------------------------------------------------
class Reader:
    """Turns notes and steps into the vectors the brain works with; each text is written once.

    Rule notes are read back from 384 bits and function notes from 64, as they are in a pack.
    """

    def __init__(self, brain: Brain, codecs: Codecs) -> None:
        self.brain, self.codecs = brain, codecs
        self._notes: dict[str, Tensor] = {}
        self._steps: dict[str, Tensor] = {}

    @torch.no_grad()
    def notes(self, notes: Sequence[Note]) -> Tensor:
        """(notes, slots, d)."""
        new = list({n.text: n for n in notes if n.text not in self._notes}.values())
        for is_rule, codec, bits in (
            (True, self.codecs["linear"], RULE_BITS),
            (False, self.codecs["short"], FUNCTION_BITS),
        ):
            part = [n.text for n in new if (n.key == "rule") == is_rule]
            for i in range(0, len(part), 512):
                texts = part[i : i + 512]
                content = self.brain.write(pad([encode(t) for t in texts]))[0]
                self._notes |= dict(zip(texts, codec.round_trip(content, bits), strict=True))
        return torch.stack([self._notes[n.text] for n in notes])

    @torch.no_grad()
    def steps(self, text: str) -> Tensor:
        """The steps of a task as the brain writes them: (steps, slots, d)."""
        parts = cues(text)
        new = [x for x in dict.fromkeys(parts) if x not in self._steps]
        if new:
            written = self.brain.write(pad([encode(x) for x in new]))[0]
            self._steps |= dict(zip(new, written, strict=True))
        return torch.stack([self._steps[x] for x in parts])


@torch.no_grad()
def answer(
    coder: AbstainingCoder, memories: Sequence[Tensor], tasks: Sequence[Task]
) -> list[tuple[str, float]]:
    """(code, the brain's own "lacking" probability) per task; tasks do not see each other."""
    out: list[tuple[str, float]] = []
    for i in range(0, len(tasks), 64):
        flat = [m.reshape(-1, coder.d) if len(m) else None for m in memories[i : i + 64]]
        judged = coder.judge(flat, [prompt_ids(t) for t in tasks[i : i + 64]])
        codes = coder.run(flat, [j.program for j in judged])
        out += [(c, j.lacking) for c, j in zip(codes, judged, strict=True)]
    return out


def _count(records: dict[RecordKey, Record], keys: Sequence[RecordKey], worked: bool) -> None:
    for k in keys:
        a, b = records.get(k, (0, 0))
        records[k] = (a + worked, b + 1)


def _wanted(left: Mapping[str, int], task: Task) -> set[str]:
    """Notes this task uses whose records are still short."""
    hit = {k for k, _ in task.program if left.get(k)}
    if left.get("rule") and any(n is not None for _, n in task.program):
        hit.add("rule")
    return hit


def earn_records(
    coder: AbstainingCoder,
    reader: Reader,
    topic: Topic,
    stream: str,
    levels: Mapping[int, float] = LEVELS,
) -> tuple[dict[RecordKey, Record], int]:
    """Use every note in 12 real tasks and count how often the code worked.

    Returns the records and the number of tasks solved. An outdated note was still correct in the
    uses that came before the change; its success level only decides when the change happened.
    """
    label = topic.number if topic.label is None else topic.label
    r = random.Random(f"III-A-{_seeds.HISTORY}-{stream}-{label}")
    jobs: list[tuple[Library, Library, Task, list[RecordKey]]] = []  # (shown, runs on, task, keys)
    for li, library in enumerate(topic.libraries):
        left = {**dict.fromkeys(library.functions, USES), "rule": USES}
        while any(left.values()):
            need = {k for k in library.functions if left[k]}
            task = make_task(r, library, 3)
            hit = _wanted(left, task)
            if not hit or (need and not hit & need):
                continue
            for k in hit:
                left[k] -= 1
            jobs.append((library, library, task, [(topic.number, li, k) for k in hit]))
    for (number, what), (old, now, key) in topic.past.items():
        for _ in range(USES):
            while True:
                task = make_task(r, now, 3)
                if any(k == key if key else n is not None for k, n in task.program):
                    break
            u = r.random()
            name = (topic.number, "outdated", number, what)
            before: list[RecordKey] = [(*name, lv) for lv, q in levels.items() if u < q]
            after: list[RecordKey] = [(*name, lv) for lv, q in levels.items() if u >= q]
            jobs += [(old, w, task, ks) for w, ks in ((old, before), (now, after)) if ks]
    memories = []
    for shown, _, task, _ in jobs:
        notes = [rule(shown)] + [function(shown, k, "signature", r) for k, _ in task.program]
        memories.append(reader.notes(r.sample(notes, len(notes))))
    records: dict[RecordKey, Record] = {}
    answers = answer(coder, memories, [t for _, _, t, _ in jobs])
    for (_, runs_on, task, keys), (code, _) in zip(jobs, answers, strict=True):
        _count(records, keys, execute(runs_on, task, code).passed)
    return records, len(jobs)


def attach_records(questions: Sequence[Question], records: Mapping[RecordKey, Record]) -> None:
    """Fill in the record of every note whose source is known."""
    for q in questions:
        q.records = [None if u is None else records[u] for u in q.uses]


def linked_group(links: Tensor, nodes: Sequence[int]) -> list[list[int]]:
    """Groups of ``nodes`` that hold on to each other through links."""
    left, out = set(nodes), []
    while left:
        group: set[int] = set()
        todo = [left.pop()]
        while todo:
            a = todo.pop()
            group.add(a)
            more = {b for b in left if links[a, b] > 0}
            left -= more
            todo += more
        out.append(sorted(group))
    return out


def largest_cluster(links: Tensor) -> list[int]:
    """The rule that does not learn: keep the largest linked group of notes."""
    return max(linked_group(links, range(len(links))), key=len, default=[])


# --- The gates -----------------------------------------------------------------------------------
SOURCES = ("tag", "record", "links")


@dataclass(frozen=True)
class GateSpec:
    """What a gate may look at, and which conflicts it is trained on."""

    sees: tuple[str, ...]
    state: bool = False
    """Whether it also sees the brain's own inner state."""
    conflicts: tuple[str, ...] = CONFLICTS


GATES: dict[str, GateSpec] = {
    "notes": GateSpec(()),
    "tag": GateSpec(("tag",)),
    "record": GateSpec(("record",)),
    "links": GateSpec(("links",)),
    "tag+record": GateSpec(("tag", "record")),
    "tag+links": GateSpec(("tag", "links")),
    "record+links": GateSpec(("record", "links")),
    "all": GateSpec(SOURCES),
    "notes+state": GateSpec((), True),
    "record+links/rule": GateSpec(("record", "links"), False, ("rule",)),
    "record+links/function": GateSpec(("record", "links"), False, ("function",)),
}
"""All gates share network, training and question order; only what they can see differs. The main
gate is ``record+links``: the project's identity stays hidden from it."""

MIX: dict[str, float] = {
    "clean": 12,
    "surplus": 22,
    "missing": 10,
    "resolvable": 10,
    "foreign present": 14,
    "foreign absent": 6,
    "outdated present": 18,
    "outdated absent": 8,
}
"""Training mixture in percent, by :func:`group`."""


def group(q: Question) -> str:
    """The kind of a question without the note it concerns, plus whether sources are known."""
    first = q.kind.split()[0]
    if first in ("foreign", "outdated"):
        return f"{first} {'absent' if q.level == 'absent' else 'present'}"
    return first


def solvable(q: Question, sees: Sequence[str]) -> bool:
    """Whether the best reader with these sources could find the right notes. Labels use this."""
    g = group(q)
    if g == "foreign present":
        return "tag" in sees or "links" in sees
    if g == "outdated present":
        return "record" in sees
    return g in ("clean", "surplus", "resolvable")


class Gate(nn.Module):
    """A three-layer transformer over notes, steps, the rule question and one decision token.

    Known defect, kept because the published results were made with it: the decision is meant to see
    how doubtful the least certain pick is, but :meth:`_worst_doubt` takes the highest *doubt
    score*. If that score starts training with the wrong sign, it follows the most certain pick,
    learns nothing and dies. That happened in seed 1 of III-A-1.0 and III-A-1.1.
    """

    def __init__(
        self,
        d_note: int,
        slots: int = 4,
        d: int = 128,
        layers: int = 3,
        heads: int = 4,
    ) -> None:
        super().__init__()
        self.heads = heads
        size = d_note * slots
        self.note, self.step, self.source = nn.Linear(size, d), nn.Linear(size, d), nn.Linear(6, d)
        self.state = nn.Linear(d_note + 1, d)
        self.role = nn.Parameter(torch.randn(4, d) * 0.02)
        self.norm_attention = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.norm_mlp = nn.ModuleList(nn.LayerNorm(d) for _ in range(layers))
        self.qkv = nn.ModuleList(nn.Linear(d, 3 * d) for _ in range(layers))
        self.out = nn.ModuleList(nn.Linear(d, d) for _ in range(layers))
        self.mlp = nn.ModuleList(
            nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
            for _ in range(layers)
        )
        self.link_bias = nn.Parameter(torch.zeros(layers, heads, 2))
        """Added to attention between two notes that are linked / known not to be linked."""
        self.ask, self.offer = nn.Linear(d, d), nn.Linear(d, d)
        self.no_note = nn.Parameter(torch.randn(d) * 0.02)
        self.lack = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.doubt = nn.Sequential(nn.Linear(3, 16), nn.GELU(), nn.Linear(16, 1))

    def forward(self, b: Mapping[str, Tensor]) -> tuple[Tensor, Tensor]:
        """Scores of every note, and last "no such note", per step and for the rule
        (B, S + 1, N + 1), and the raw "not enough information" score (B)."""
        batch, n = b["note"].shape[:2]
        s = b["step"].size(1)
        x = torch.cat(
            (
                self.note(b["note"].flatten(2)) + self.source(b["source"]) + self.role[0],
                self.step(b["step"].flatten(2)) + self.role[1],
                self.role[2].expand(batch, 1, -1),
                self.role[3].expand(batch, 1, -1) + self.state(b["state"])[:, None],
            ),
            1,
        )
        always = torch.ones(batch, 2, dtype=torch.bool)
        keep = torch.cat((b["has_note"], b["has_step"], always), 1)
        t = x.size(1)
        for i in range(len(self.qkv)):
            qkv = self.qkv[i](self.norm_attention[i](x)).view(batch, t, 3, self.heads, -1)
            q, k, v = qkv.permute(2, 0, 3, 1, 4)
            w = q @ k.transpose(-1, -2) / q.size(-1) ** 0.5
            bias = torch.einsum("bxyc,hc->bhxy", b["links"], self.link_bias[i])
            w = w + F.pad(bias, (0, t - n, 0, t - n))
            w = w.masked_fill(~keep[:, None, None], -1e4)
            x = x + self.out[i]((w.softmax(-1) @ v).transpose(1, 2).reshape(batch, t, -1))
            x = x + self.mlp[i](self.norm_mlp[i](x))
        offers = torch.cat((self.offer(x[:, :n]), self.no_note.expand(batch, 1, -1)), 1)
        pick = self.ask(x[:, n : n + s + 1]) @ offers.transpose(1, 2) / x.size(-1) ** 0.5
        pick = pick.masked_fill(~F.pad(b["has_note"], (0, 1), value=True)[:, None], -1e4)
        return pick, self.lack(x[:, -1])[:, 0] + self._worst_doubt(pick, b["has_step"], n)

    def _worst_doubt(self, pick: Tensor, has_step: Tensor, n: int) -> Tensor:
        """The highest doubt score among the picks (see the note on the class)."""
        p = pick.softmax(-1)
        top = p[..., :-1].topk(2, -1).values if n > 1 else F.pad(p[..., :-1], (0, 1))
        real = F.pad(has_step, (0, 1), value=True)
        doubt = self.doubt(torch.cat((top, p[..., -1:]), -1))[..., 0]
        return doubt.masked_fill(~real, -1e4).amax(1)


def gate_inputs(
    questions: Sequence[Question],
    contents: Sequence[Tensor],
    steps: Sequence[Tensor],
    sees: Sequence[str],
    states: Sequence[Tensor] | None = None,
) -> dict[str, Tensor]:
    """Everything a gate sees, plus the target picks under ``due``.

    A source the gate may not see looks "unknown" in every question.
    """
    b_, d = len(questions), contents[0].size(-1)
    n_ = max(len(q.notes) for q in questions)
    s_ = max(len(s) for s in steps)
    b = {
        "note": torch.zeros(b_, n_, 4, d),
        "has_note": torch.zeros(b_, n_, dtype=torch.bool),
        "step": torch.zeros(b_, s_, 4, d),
        "has_step": torch.zeros(b_, s_, dtype=torch.bool),
        "source": torch.zeros(b_, n_, 6),
        "links": torch.zeros(b_, n_, n_, 2),
        "state": torch.zeros(b_, d + 1),
        "due": torch.zeros(b_, s_ + 1, n_ + 1),
    }
    for i, q in enumerate(questions):
        n, s = len(q.notes), len(steps[i])
        b["note"][i, :n], b["has_note"][i, :n] = contents[i], True
        b["step"][i, :s], b["has_step"][i, :s] = steps[i], True
        for j in range(n):
            tag, record = q.tags[j], q.records[j] if q.records else None
            if "tag" in sees and tag is not None:
                b["source"][i, j, tag] = 1
            if "record" in sees and record is not None:
                b["source"][i, j, 2] = 1
                b["source"][i, j, 3] = record[0] / record[1] * 2 - 1
        if "links" in sees:
            b["links"][i, :n, :n, 0], b["links"][i, :n, :n, 1] = q.links, 1 - q.links
        if states is not None:
            b["state"][i] = states[i]
        for j, x in enumerate(q.due):
            row = s_ if j == len(q.due) - 1 else j
            if x < 0:
                b["due"][i, row, n_] = 1
            elif q.rival >= 0 and q.notes[x].key == q.notes[q.rival].key and not solvable(q, sees):
                b["due"][i, row, [x, q.rival]] = 0.5  # cannot be told apart: both equally
            else:
                b["due"][i, row, x] = 1
    return b


def gate_loss(
    pick: Tensor, lacking: Tensor, due: Tensor, answerable: Tensor, share: float
) -> tuple[Tensor, Tensor]:
    """(loss of the picks, loss of the decision).

    ``share`` is the fraction of unanswerable questions in this gate's training; the two decisions
    are weighted 25 to 75 in every gate, whatever that fraction is.
    """
    weight = torch.where(answerable, 0.75 / (1 - share), 0.25 / share)
    decision = F.binary_cross_entropy_with_logits(lacking, (~answerable).float(), reduction="none")
    return -(due * pick.log_softmax(-1)).sum() / due.sum(), (decision * weight).mean()


Decision = tuple[list[int], float]
"""(positions of the notes to pass on, probability that the information is not enough)."""


def read_decisions(
    pick: Tensor, lacking: Tensor, steps: Sequence[Tensor], width: int
) -> list[Decision]:
    """Scores -> decisions. "No such note" affects only the refusal; a note is always passed on."""
    best = pick[:, :, :-1].argmax(-1).tolist()
    return [
        (sorted({*row[: len(s)], row[width]}), float(torch.sigmoid(x)))
        for row, s, x in zip(best, steps, lacking, strict=True)
    ]


@torch.no_grad()
def decide(
    gate: Gate,
    questions: Sequence[Question],
    contents: Sequence[Tensor],
    steps: Sequence[Tensor],
    sees: Sequence[str],
    use_state: bool = False,
    inputs: Callable[..., dict[str, Tensor]] = gate_inputs,
) -> list[Decision]:
    """Which notes to pass on for each question, and whether to refuse."""
    out: list[Decision] = []
    for i in range(0, len(questions), 256):
        part = slice(i, i + 256)
        states = None
        if use_state:
            states = [q.state for q in questions[part] if q.state is not None]
        b = inputs(questions[part], contents[part], steps[part], sees, states)
        pick, lacking = gate(b)
        out += read_decisions(pick, lacking, steps[part], b["step"].size(1))
    return out
