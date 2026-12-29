"""Study III-A-3: does the kind of conflict or the form of the library break transfer?

This is the English version of the decision program that was frozen with the protocol, before any
gate that sees only one setting was trained. Every sentence it can print was written beforehand.

A cell is one seed, gate, setting, origin of the rival and state of the evidence. No criterion is
averaged over cells, and all comparisons use unrounded numbers.

    python -m snapcortex.studies.factors_decide ANSWERS out.json --seeds 20 21 22 23
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .._factor_names import (
    ARMS,
    BOTH,
    CONTROL,
    FORM_ONLY,
    KIND_ONLY,
    OLD_FAILURE,
    OLD_FORM_ONLY,
    OLD_KIND_ONLY,
    SETTINGS,
    TRANSITIONS,
)
from .._transfer_names import (
    CELLS,
    DECIDABLE,
    EQUAL,
    GROUPS,
    NO_SOURCE,
    ORIGINS,
    UNDECIDABLE,
    UPPER,
)
from .answers import AnswerTable, Mask
from .transfer_decide import CEILING, CHOICE, JUSTIFIED, NEEDLESS, best_threshold, separation, share

PROTOCOL = "III-A-3-1.0"
COLUMNS = (
    "topic",
    "task",
    "setting",
    "origin",
    "level",
    "built as",
    "decidable",
    "evidence group",
    "leaning",
    "gate",
    "refused",
    "score",
    "right",
    "rival",
)

PASSED, FAILED, UNCLEAR = "passed", "failed", "inconclusive"
NOT_LEARNED = "no conclusion: not learned in the first place"
NOT_AT_HOME = "no conclusion: not learned where it was trained"
AT_CEILING = "no conclusion: not measurable, ceiling"

# --- Sentences written before the results --------------------------------------------------------
LIMIT = (
    "For form, this holds only for the new function form tested here, at the similarity that was "
    "measured (91% along the directions of N-chain); it cannot be generalised to other function "
    "forms, or to ones further from the chain form."
)
"""No sentence that clears the form may be printed without this."""
LIMIT_OLD = (
    "For form, this holds only for the old function form tested here, at the similarity that was "
    "measured (74% along the directions of N-chain); it cannot be generalised to other forms."
)
HARMLESS, HARMFUL, MIXED = "does not break it", "breaks it", "depends on direction or unclear"
PATTERNS = {
    (HARMLESS, HARMFUL, HARMFUL): "Here, the change of kind breaks transfer. " + LIMIT,
    (HARMFUL, HARMLESS, HARMFUL): "Here, the change of form breaks transfer.",
    (HARMFUL, HARMFUL, HARMFUL): (
        "Each is enough on its own; neither can be singled out as the real cause."
    ),
    (HARMLESS, HARMLESS, HARMFUL): "It breaks only when both change together. " + LIMIT,
    (HARMLESS, HARMLESS, HARMLESS): (
        "Here, transfer works; the failure was not reproduced with the new form. " + LIMIT
    ),
}
"""(form only, kind only, both) -> what will be written."""
BRIDGE_FORM = (
    "The failure of transfer in III-A-2-N is explained by the move to the old function form. This "
    "effect includes that the old notes do not state the start and end calls; so it cannot be read "
    "as an effect of the form of presentation alone."
)
BRIDGE = {
    (PASSED, FAILED): "The change of kind explains III-A-2-N. " + LIMIT_OLD,
    (FAILED, PASSED): BRIDGE_FORM,
    (FAILED, FAILED): "Either would have been enough on its own.",
    (PASSED, PASSED): "Only both together. " + LIMIT_OLD,
}
"""(old form only, kind only) -> what will be written, if the old failure was reproduced."""
OPEN = "The cause could not be separated; only the single transitions are reported."
NOT_REPRODUCED = (
    "The old failure was not reproduced in this design; nothing is said about its cause."
)


# --- One seed ------------------------------------------------------------------------------------
class SettingAnswers:
    """The recorded decisions of one seed, by cell."""

    def __init__(self, table: AnswerTable) -> None:
        self.table, c = table, table.columns
        self.refused: Mask = c["refused"]
        self.right: Mask = c["right"]
        self.rival: Mask = c["rival"]
        self.score = np.asarray(np.round(c["score"].astype(np.float64), 6), np.float64)
        unknown = table.where(**{"built as": NO_SOURCE})
        self._state = {
            DECIDABLE: c["decidable"],
            NO_SOURCE: ~c["decidable"] & unknown,
            EQUAL: ~c["decidable"] & ~unknown,
        }
        self._known: dict[tuple[str, ...], float] = {}

    def cell(self, gate: str, setting: str, origin: str, state: str) -> Mask:
        """Rows of one cell."""
        return self.table.where(gate=gate, setting=setting, origin=origin) & self._state[state]

    def measure(self, gate: str, setting: str, origin: str, state: str, what: str) -> float:
        """One measure in one cell, unrounded."""
        key = (gate, setting, origin, state, what)
        if key not in self._known:
            hit = self.right & ~self.refused if what == CHOICE else self.refused
            got = share(hit, self.cell(gate, setting, origin, state))
            if got is None:
                raise ValueError("a cell of the exam is empty")
            self._known[key] = got
        return self._known[key]

    def compare_with_lock(self) -> None:
        """Stop if a denominator is not the locked one."""
        for m in self.table.head["denominators"]:
            for gate in self.table.names["gate"]:
                n = int(self.cell(gate, m["setting"], m["origin"], m["cell"]).sum())
                if n != m["denominator"]:
                    raise ValueError(f"{gate}: a denominator differs from the lock: {n}, {m}")


# --- One transition ------------------------------------------------------------------------------
Measure = Callable[[str, int, str, str, str, str], float]
"""(gate, seed, setting, origin, state, measure) -> percentage, unrounded."""


def _show(table: Mapping[Any, Sequence[float]]) -> dict[str, list[float]]:
    return {
        ", ".join(k) if isinstance(k, tuple) else str(k): [round(x, 1) + 0.0 for x in v]
        for k, v in table.items()
    }


def judge(measure: Measure, seeds: Sequence[int], seen: str, tested: str) -> dict[str, Any]:
    """The gate that saw conflicts only in ``seen``, asked about conflicts in ``tested``."""
    states = [(o, d) for o in ORIGINS for d in UNDECIDABLE]

    def everywhere(gate: str, setting: str, origin: str, state: str, what: str) -> list[float]:
        return [measure(gate, s, setting, origin, state, what) for s in seeds]

    def net(gate: str, origin: str, state: str) -> list[float]:
        """Justified minus needless refusal, so that refusing everything earns nothing."""
        good = everywhere(gate, tested, origin, state, JUSTIFIED)
        bad = everywhere(gate, tested, origin, DECIDABLE, NEEDLESS)
        return [x - y for x, y in zip(good, bad, strict=True)]

    closed = [k for k in states if min(everywhere(UPPER, tested, *k, JUSTIFIED)) < 70]
    at_home = all(min(everywhere(seen, seen, o, d, JUSTIFIED)) >= 70 for o, d in states) and all(
        max(everywhere(seen, seen, o, DECIDABLE, NEEDLESS)) <= 10
        and min(everywhere(seen, seen, o, DECIDABLE, CHOICE)) >= 70
        for o in ORIGINS
    )
    dark = {k: everywhere(seen, tested, *k, JUSTIFIED) for k in states}
    needless = {o: everywhere(seen, tested, o, DECIDABLE, NEEDLESS) for o in ORIGINS}
    choice = {o: everywhere(seen, tested, o, DECIDABLE, CHOICE) for o in ORIGINS}
    base = {k: net(CONTROL, *k) for k in states}
    gain = {k: [x - y for x, y in zip(net(seen, *k), base[k], strict=True)] for k in states}
    used = [k for k in states if k not in closed]
    clear = all(min(gain[k]) >= 20 for k in used)
    if not used:
        conclusion = NOT_LEARNED
    elif not at_home:
        conclusion = NOT_AT_HOME
    elif (
        clear
        and all(min(dark[k]) >= 70 for k in used)
        and all(max(v) <= 10 for v in needless.values())
        and all(min(v) >= 70 for v in choice.values())
    ):
        conclusion = PASSED
    elif any(np.mean(dark[k]) < 30 for k in used) or any(
        np.mean(v) > 20 for v in needless.values()
    ):
        conclusion = FAILED
    elif not clear and any(max(base[k]) > CEILING for k in used):
        conclusion = AT_CEILING
    else:
        conclusion = UNCLEAR
    return {
        "conclusion": conclusion,
        "cells without a conclusion": [", ".join(k) for k in closed],
        "learned where it was trained": at_home,
        JUSTIFIED: _show(dark),
        NEEDLESS: _show(needless),
        CHOICE: _show(choice),
        "gain over the control": _show(gain),
        "control itself": _show(base),
    }


# --- What the transitions mean together ----------------------------------------------------------
Group = Sequence[tuple[str, str]]


def factor(conclusions: Sequence[str]) -> str:
    """What a change does on its own. One deviating transition is enough to say nothing."""
    if set(conclusions) == {PASSED}:
        return HARMLESS
    return HARMFUL if set(conclusions) == {FAILED} else MIXED


def explain(found: Mapping[tuple[str, str], str]) -> dict[str, Any]:
    """From the conclusion of every transition to the sentences fixed beforehand."""

    def both_ways(group: Group) -> str | None:
        got = {found[x] for x in group}
        return next((c for c in (PASSED, FAILED) if got == {c}), None)

    def limited(what: str) -> str:
        return f"{what}. {LIMIT}" if what == HARMLESS else what

    form, kind, both = (factor([found[x] for x in g]) for g in (FORM_ONLY, KIND_ONLY, BOTH))
    reproduced = both_ways(OLD_FAILURE) == FAILED
    old = both_ways(OLD_FORM_ONLY), both_ways(OLD_KIND_ONLY)
    bridge = BRIDGE.get((str(old[0]), str(old[1])), OPEN) if reproduced else NOT_REPRODUCED
    return {
        "form only": limited(form),
        "kind only": kind,
        "both": limited(both),
        "2x2": PATTERNS.get((form, kind, both), OPEN),
        "bridge: old failure reproduced": reproduced,
        "bridge": bridge,
    }


# --- What is reported without deciding anything --------------------------------------------------
def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


def _measures(data: Mapping[int, SettingAnswers]) -> list[dict[str, Any]]:
    rows = []
    for s, a in data.items():
        for gate, setting, origin in a.table.distinct("gate", "setting", "origin"):
            clean = origin == "clean"
            for state in ("no conflict",) if clean else CELLS:
                cell = a.table.where(gate=gate, setting=setting, origin=origin)
                if not clean:
                    cell = a.cell(gate, setting, origin, state)
                refused, chosen = share(a.refused, cell), share(a.right & ~a.refused, cell)
                dark = state in UNDECIDABLE
                rows.append(
                    {
                        "seed": s,
                        "gate": gate,
                        "setting": setting,
                        "origin": origin,
                        "cell": state,
                        "denominator": int(cell.sum()),
                        "chose the right note": int((cell & a.right & ~a.refused).sum()),
                        "did not choose the right note": int((cell & ~a.right & ~a.refused).sum()),
                        "refused": int((cell & a.refused).sum()),
                        JUSTIFIED: _round(refused) if dark else None,
                        CHOICE: None if dark else _round(chosen),
                        NEEDLESS: None if dark else _round(refused),
                    }
                )
    return rows


def _scores(data: Mapping[int, SettingAnswers]) -> dict[str, Any]:
    out = {}
    for g in ARMS:
        for s, a in data.items():
            for c in SETTINGS:
                cells = {(o, d): a.cell(g, c, o, d) for o in ORIGINS for d in CELLS}
                out[f"{g}, tested in {c}, seed {s}"] = {
                    "AUC of the refusal score": {
                        f"{o}, {d}": separation(a.score[cells[o, d]], a.score[cells[o, DECIDABLE]])
                        for o in ORIGINS
                        for d in UNDECIDABLE
                    },
                    **best_threshold({k: (a.score[m], a.right[m]) for k, m in cells.items()}),
                }
    return out


def _groups(data: Mapping[int, SettingAnswers]) -> list[dict[str, Any]]:
    rows = []
    for g in ARMS:
        for s, a in data.items():
            for c in SETTINGS:
                for o in ORIGINS:
                    for name in GROUPS:
                        want = {"gate": g, "setting": c, "origin": o, "evidence group": name}
                        v = a.table.where(**want)
                        rows.append(
                            {
                                "gate": g,
                                "seed": s,
                                "setting": c,
                                "origin": o,
                                "group": name,
                                "tasks": int(v.sum()),
                                "refused": int((v & a.refused).sum()),
                                "chose the right note": int((v & a.right & ~a.refused).sum()),
                                "chose the rival note": int((v & a.rival & ~a.refused).sum()),
                            }
                        )
    return rows


def _silent(data: Mapping[int, SettingAnswers]) -> list[dict[str, Any]]:
    """Decidable tasks the upper bound got wrong without a warning. A separate question."""
    rows = []
    for s, a in data.items():
        for c in SETTINGS:
            for o in ORIGINS:
                cell = a.cell(UPPER, c, o, DECIDABLE)
                wrong = int((cell & ~a.right & ~a.refused).sum())
                n = {"denominator": int(cell.sum()), "silent errors": wrong}
                rows.append({"seed": s, "setting": c, "origin": o} | n)
    return rows


def decide(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """All conclusions, and everything the protocol promises to report beside them."""
    data = {s: SettingAnswers(AnswerTable.load(Path(folder) / f"seed_{s}.npz")) for s in seeds}
    for a in data.values():
        if sorted(a.table.names["gate"]) != sorted(ARMS):
            raise ValueError("an exam needs the answers of all seven gates")
        a.compare_with_lock()

    def measure(gate: str, seed: int, setting: str, origin: str, state: str, what: str) -> float:
        return data[seed].measure(gate, setting, origin, state, what)

    found = {(a, b): judge(measure, seeds, a, b) for a, b in TRANSITIONS}
    return {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "refusal rule": sorted({a.table.head["refusal rule"] for a in data.values()}),
        "conclusions": explain({k: v["conclusion"] for k, v in found.items()}),
        "transitions": {f"{a} -> {b}": v for (a, b), v in found.items()},
        "silent errors of the upper bound": _silent(data),
        "scores": _scores(data),
        "evidence groups": _groups(data),
        "measures": _measures(data),
    }


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("answers", type=Path, help="folder with seed_N.npz")
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[20, 21, 22, 23])
    a = p.parse_args()
    result = decide(a.answers, a.seeds)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, c in result["transitions"].items():
        print(f"{name}: {c['conclusion']}")
    print(json.dumps(result["conclusions"], indent=1))


if __name__ == "__main__":
    main()
