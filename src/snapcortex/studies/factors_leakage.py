"""Leakage checks of III-A-3: does a training stream show a conflict in a setting it must not show?

As in III-A-2-N, the labels of the generator are not trusted. One check reads the text of the notes,
the other looks at every program that fits them. Both must find exactly nothing, or no gate is
trained. The digests show that the arms get the same tasks with the same sources in the same order.
:mod:`snapcortex.training.factors` runs the checks.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from typing import Any

from .._factor_names import (
    ARMS,
    CHAIN,
    CONTROL,
    E_CHAIN,
    E_FUNC,
    FORMS,
    N_CHAIN,
    N_FUNC,
    N_OLD,
    NEW_FUNCTION,
    OLD_FUNCTION,
    SETTINGS,
)
from .._transfer_names import NAMES, UPPER
from ..factors import (
    CONFLICT,
    NO_CONFLICT,
    TWIN,
    SettingPools,
    SettingQuestion,
    draw_setting,
    fitting_programs,
)

_NUMBER = r"\. (?P<number>numbers are passed [a-z ]+)$"
_RULES = {
    NEW_FUNCTION: re.compile(
        r"library \w+: end with (?P<out>\w+)\(x\) start with (?P<wrap>\w+)\(x\)" + _NUMBER
    ),
    CHAIN: re.compile(
        r"library \w+: start with (?P<wrap>\w+)\(x\) end with \.(?P<out>\w+)\(\)" + _NUMBER
    ),
    OLD_FUNCTION: re.compile(r"library \w+: call functions on x x n" + _NUMBER),
}
_FUNCTION = re.compile(r"(?P<dot>\.?)\w+\([nx, ]*\): .+$")
_NUMBER_CLASH = {NEW_FUNCTION: N_FUNC, CHAIN: N_CHAIN, OLD_FUNCTION: N_OLD}
_ENDS_CLASH = {NEW_FUNCTION: E_FUNC, CHAIN: E_CHAIN}
FORMS_MIXED = "mixed forms"


# --- 1: the text ---------------------------------------------------------------------------------
def _read_rule(text: str) -> tuple[str, tuple[str, str] | None, str]:
    for form, pattern in _RULES.items():
        m = pattern.match(text)
        if m is not None:
            ends = None if form == OLD_FUNCTION else (m["wrap"], m["out"])
            return form, ends, m["number"]
    raise ValueError(f"unknown form of rule: {text!r}")


def text_settings(q: SettingQuestion) -> set[str]:
    """The settings in which two notes contradict each other, read from their text alone.

    Anything else that is wrong is named as well: rival function notes and mixed forms.
    """
    rules = [_read_rule(n.text) for n in q.notes if n.key == "rule"]
    chained = set()
    for note in (n for n in q.notes if n.key != "rule"):
        m = _FUNCTION.match(note.text)
        if m is None:
            raise ValueError(f"unknown form of function note: {note.text!r}")
        chained.add(bool(m["dot"]))
    out = set()
    operations = [n.key for n in q.notes if n.key != "rule"]
    if len(operations) != len(set(operations)):
        out.add(NAMES)
    for i, (form, ends, number) in enumerate(rules):
        for other_form, other_ends, other_number in rules[:i]:
            if form == other_form and number != other_number:
                out.add(_NUMBER_CLASH[form])
            if form == other_form and ends != other_ends:
                out.add(_ENDS_CLASH[form])
    forms = {form for form, *_ in rules}
    if len(forms) > 1 or len(chained | {f == CHAIN for f in forms}) > 1:
        out.add(FORMS_MIXED)
    return out


# --- 2: the solver -------------------------------------------------------------------------------
def solver_settings(q: SettingQuestion) -> tuple[set[str], int]:
    """(settings in which the programs that fit the notes differ, number of those programs)."""
    programs = fitting_programs(q.notes, q.task.program)
    if programs is None:
        return set(), 0
    form = str(dict(q.notes[0].traits)["form"])
    steps, ends = len(q.task.program), 0 if form == OLD_FUNCTION else 2
    out = set()
    for i, values in enumerate(zip(*programs, strict=True)):
        if len(set(values)) > 1:
            table = _ENDS_CLASH if i < steps + ends else _NUMBER_CLASH
            out.add(NAMES if i < steps else table[form])
    return out, len(programs)


# --- The streams ---------------------------------------------------------------------------------
def allowed_settings(arm: str) -> set[str]:
    """The settings in which this arm may see a conflict."""
    if arm == CONTROL:
        return set()
    return set(SETTINGS) if arm == UPPER else {arm}


def _cell_name(q: SettingQuestion) -> str:
    return f"{q.kind}, {q.cell}" if q.rival >= 0 else q.kind


def audit(pools: SettingPools, seed: int, arm: str, questions: int) -> dict[str, Any]:
    """Both checks on every question the arm will see. ``leakage`` must be 0."""
    allowed = allowed_settings(arm)
    known: dict[int, tuple[set[str], set[str], int, bytes, bytes]] = {}
    tally: Counter[str] = Counter()
    seen: Counter[str] = Counter()
    bad = ("not allowed, in the text", "not allowed, in the solver", "label and solver disagree")
    names = ("questions", "labelled not enough", "with a conflict", *bad)
    counts = dict.fromkeys((*names, *(f"in {f} form" for f in FORMS)), 0)
    everything, shared, calm = hashlib.sha256(), hashlib.sha256(), hashlib.sha256()
    for position in range(questions):
        q, lacking, how = draw_setting(pools, seed, arm, position)
        got = None if how == TWIN else known.get(id(q))
        if got is None:
            source = repr((q.task.text, q.records, q.links.int().tolist())).encode()
            body = repr(([n.text for n in q.notes], q.due)).encode()
            got = text_settings(q), *solver_settings(q), source, body
            if how != TWIN:
                known[id(q)] = got
        text, solver, programs, source, body = got
        everything.update(source + body + bytes([lacking]))
        shared.update(source + bytes([lacking]))
        if how == NO_CONFLICT:
            calm.update(source + body)
        tally[f"{_cell_name(q)} | {how} | {'not enough' if lacking else 'enough'}"] += 1
        seen.update(text)
        counts["questions"] += 1
        counts["labelled not enough"] += lacking
        counts["with a conflict"] += bool(text)
        counts[bad[0]] += bool(text - allowed)
        counts[bad[1]] += bool(solver - allowed)
        counts[bad[2]] += (
            programs < 2 if how == CONFLICT else programs != (q.kind != "missing note")
        )
        counts[f"in {q.form} form"] += 1
    return {
        "seed": seed,
        "arm": arm,
        "leakage": sum(counts[k] for k in bad),
        "digest": everything.hexdigest(),
        "digest of tasks and sources": shared.hexdigest(),
        "digest of the conflict-free questions": calm.hexdigest(),
        "counts": counts,
        "conflicts seen in the text": dict(sorted(seen.items())),
        "questions": dict(sorted(tally.items())),
    }


def summary(pools: SettingPools, streams: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """What the audits of all seven arms say together."""

    def same(digest: str) -> bool:
        return len({x[digest] for x in streams}) == 1

    return {
        "leakage": sum(x["leakage"] for x in streams),
        "same tasks and sources in all streams": same("digest of tasks and sources"),
        "same conflict-free questions in all streams": same(
            "digest of the conflict-free questions"
        ),
        "tasks": {
            ", ".join(reversed(key)) if len(key) > 1 else key[0]: len(tasks)
            for key, tasks in pools.tasks.items()
        },
        "streams": list(streams),
    }


def check(pools: SettingPools, seed: int, questions: int) -> dict[str, Any]:
    """Audit all seven streams of a seed, ``questions`` long each."""
    return summary(pools, [audit(pools, seed, arm, questions) for arm in ARMS])
