"""Leakage checks of III-A-2-N: does any training stream show the kind it must not see?

The checks do not trust the labels of the generator. One reads the text of the notes, one counts
every program the notes allow, and one looks at the notes the way the brain reads them. The first
two must find exactly nothing, or no gate is trained. :mod:`snapcortex.training.transfer` runs them.
"""

from __future__ import annotations

import copy
import hashlib
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from itertools import product
from typing import Any

import torch
from torch import Tensor

from .. import _seeds
from .._transfer_names import CALLS, KINDS, NAMES, NUMBER, OTHER, UPPER
from ..brain import Brain
from ..codec import Codecs
from ..conflicts import Note, VerdictClass, function, needed_traits, rule, verdict
from ..gate import Question, Reader
from ..library import QUIRKS, invent_name, make_library
from ..transfer import MADE_UP, Pools, arms, draw

_RULE = re.compile(
    r"library \w+: (?:call functions on x (?P<order>n x|x n)"
    r"|start with (?P<wrap>\w+)\(x\) end with \.(?P<out>\w+)\(\))\. "
    r"(?P<number>numbers are passed [a-z ]+?)(?:\. (?P<made_up>.+))?$"
)
_FUNCTION = re.compile(r"(?P<dot>\.?)(?P<name>\w+)\((?P<order>[nx, ]*)\): .+$")


# --- 1: the text ---------------------------------------------------------------------------------
def facts(note: Note) -> dict[str, object]:
    """What the text of a note says, by kind of fact."""
    m = (_RULE if note.key == "rule" else _FUNCTION).match(note.text)
    if m is None:
        raise ValueError(f"unknown form of note: {note.text!r}")
    if note.key != "rule":
        return {"style": m["dot"], "order": m["order"], NAMES: m["name"]}
    return {
        "style": m["wrap"] is not None,
        "order": m["order"],
        CALLS: (m["wrap"], m["out"]),
        NUMBER: m["number"],
        MADE_UP: m["made_up"],
    }


def text_conflicts(notes: Sequence[Note]) -> set[str]:
    """The kinds of fact in which two notes about the same thing disagree."""
    by, out = defaultdict(list), set()
    for note in notes:
        by[note.key].append(facts(note))
    for same in by.values():
        for i, a in enumerate(same):
            for b in same[:i]:
                out |= {k for k in a if a[k] != b[k]}
    return out


# --- 2: the solver -------------------------------------------------------------------------------
_KIND_OF_TRAIT = {"quirk": NUMBER, "wrap": CALLS, "out": CALLS}


def solver_conflicts(q: Question) -> set[str]:
    """The kinds of fact in which the programs that fit the notes differ."""
    pools = [[n for n in q.notes if n.key == k] for k, _ in q.task.program]
    rules = [n for n in q.notes if n.key == "rule"]
    programs: list[dict[object, object]] = []
    for pick in product(rules, *pools) if rules and all(pools) else ():
        traits: dict[str, str | bool] = {}
        if not all(traits.setdefault(a, v) == v for n in pick for a, v in n.traits):
            continue
        program: dict[object, object] = {
            a: traits[a] for a in needed_traits(traits["style"], q.task.program)
        }
        for (k, _), n in zip(q.task.program, pick[1:], strict=True):
            program[NAMES, k] = n.library.functions[n.key]
        programs.append(program)
    return {
        NAMES if isinstance(a, tuple) else _KIND_OF_TRAIT.get(str(a), str(a))
        for x in programs
        for a in x
        if any(y.get(a) != x[a] for y in programs)
    }


def allowed_kinds(held_out: str | None, arm: str) -> set[str]:
    """The kinds of fact in which notes of this arm may disagree."""
    if arm == UPPER or held_out is None:
        return set(KINDS)
    if arm == "G1":
        return set()
    return {OTHER[held_out]} | ({MADE_UP} if arm == "G3" else set())


def audit(
    pools: Pools, seed: int, held_out: str | None, arm: str, questions: int
) -> dict[str, Any]:
    """Both checks on every question the arm will see. ``leakage`` must be 0.

    The digest covers notes, targets, records, tasks and labels in training order.
    """
    allowed = allowed_kinds(held_out, arm)
    known: dict[int, tuple[set[str], set[str], VerdictClass]] = {}
    tally: Counter[str] = Counter()
    counts = dict.fromkeys(
        (
            "questions",
            "labelled not enough",
            "with a conflict",
            "function-name conflict",
            "held-out kind",
            "not allowed",
            "with a made-up fact",
            "label and solver disagree",
        ),
        0,
    )
    digest = hashlib.sha256()
    for position in range(questions):
        q, lacking, how = draw(pools, seed, held_out, arm, position)
        made_up = any(MADE_UP in dict(n.traits) for n in q.notes)
        as_built = how == "real" and not made_up
        got = known.get(id(q)) if as_built else None
        if got is None:
            sure = verdict(q.notes, q.library, q.task).kind
            got = text_conflicts(q.notes), solver_conflicts(q), sure
            if as_built:
                known[id(q)] = got
        text, solver, sure = got
        shown = ([n.text for n in q.notes], q.due, q.records, q.task.text, lacking)
        digest.update(repr(shown).encode())
        expected = {"missing note": "incomplete", "foreign": "ambiguous", "outdated": "ambiguous"}
        tally[f"{q.kind}, {how} | {'not enough' if lacking else 'enough'}"] += 1
        counts["questions"] += 1
        counts["labelled not enough"] += lacking
        counts["with a conflict"] += bool(text)
        counts["function-name conflict"] += NAMES in text or NAMES in solver
        counts["held-out kind"] += held_out in text or held_out in solver
        counts["not allowed"] += bool(text - allowed) or bool(solver - allowed)
        counts["with a made-up fact"] += made_up
        counts["label and solver disagree"] += sure != expected.get(q.kind, "unique")
    return {
        "seed": seed,
        "held out": held_out or "none",
        "arm": arm,
        "leakage": counts["held-out kind"] + counts["not allowed"],
        "digest": digest.hexdigest(),
        "counts": counts,
        "questions": dict(sorted(tally.items())),
    }


# --- 3: the brain's reading ----------------------------------------------------------------------
KEEP = 0.95
"""The directions of a kind hold this share of its differences."""


def changed_pairs(rng: random.Random, kind: str, count: int = 700) -> list[tuple[Note, Note]]:
    """Notes of training libraries before and after exactly one fact changed."""
    out: list[tuple[Note, Note]] = []
    while len(out) < count:
        library = make_library(rng, "train", 14)
        old = copy.copy(library)
        old.functions, old._namespace = dict(library.functions), {}
        used = {*library.functions.values(), library.wrap, library.out, library.name}
        if kind == NAMES:
            k = rng.choice(sorted(library.functions))
            old.functions[k] = invent_name(rng, used, "train")
            wording = rng.random()
            a, b = (function(x, k, "signature", random.Random(wording)) for x in (library, old))
            out.append((a, b))
            continue
        if kind == NUMBER:
            old.quirk = rng.choice([q for q in QUIRKS if q != library.quirk])
        elif library.style == "chain":
            old.wrap = invent_name(rng, used, "train")
            old.out = invent_name(rng, used, "train")
        else:
            continue
        out.append((rule(library), rule(old)))
    return out


def directions(differences: Tensor) -> Tensor:
    """The main directions of a set of differences, one per row."""
    _, s, v = torch.linalg.svd(differences, full_matrices=False)
    share = (s**2).cumsum(0) / (s**2).sum()
    return v[: int((share < KEEP).sum()) + 1]


def reading_check(brain: Brain, codecs: Codecs, seed: int, pools: Pools) -> dict[str, Any]:
    """How far artificial differences point towards the held-out kind.

    They must not do so more than the one real kind that training allows. The protocol records
    that this holds with the number rule held out and fails with the start/end call held out.
    """
    reader, r = Reader(brain, codecs), random.Random(f"{_seeds.DIRECTIONS}-{seed}")

    def difference(pairs: Sequence[tuple[Note, Note]]) -> Tensor:
        after, before = (reader.notes([p[i] for p in pairs]).flatten(1) for i in (1, 0))
        return after - before

    real = {k: difference(changed_pairs(r, k)) for k in (NUMBER, CALLS, NAMES)}
    out: dict[str, Any] = {}
    for held_out in KINDS:
        pairs: list[tuple[Note, Note]] = []
        position = 0
        while len(pairs) < 700:
            q, _, how = draw(pools, seed, held_out, "G3", position)
            position += 1
            if how == "artificial":
                pairs.append((q.notes[q.partner], q.notes[q.rival]))
        made_up, towards = difference(pairs), directions(real[held_out])

        def share(d: Tensor) -> float:
            return round(100 * float(((d @ towards.T) ** 2).sum() / (d**2).sum()), 1)  # noqa: B023

        others = {k: share(d) for k, d in real.items() if k != held_out}
        limit = others[OTHER[held_out]]
        out[held_out] = {
            "artificial": share(made_up),
            "other real kinds": others,
            "median size of the artificial difference": round(
                float(made_up.norm(dim=1).median()), 1
            ),
            "limit": limit,
            "held": share(made_up) <= limit,
        }
    return out


@torch.no_grad()
def check(brain: Brain, codecs: Codecs, seed: int, pools: Pools, questions: int) -> dict[str, Any]:
    """All three checks on all nine streams of a seed, ``questions`` long each."""
    streams = [audit(pools, seed, h, a, questions) for h, a in arms()]
    distinct = {id(q) for tasks in pools.tasks.values() for task in tasks for q in task}
    return {
        "distinct questions": len(distinct),
        "streams": streams,
        "directions of the artificial difference": reading_check(brain, codecs, seed, pools),
        "leakage in text and solver": sum(x["leakage"] for x in streams),
        "label and solver disagree": sum(x["counts"]["label and solver disagree"] for x in streams),
    }
