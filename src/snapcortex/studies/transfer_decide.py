"""Study III-A-2-N: from recorded decisions to conclusions.

This is the English version of the decision program that was frozen with the protocol, before any
gate was trained. It was published before any result of the main experiment was reported.

A cell is one seed, test (the held-out kind), origin of the rival and state of the evidence. No
criterion is averaged over cells, and all comparisons use unrounded numbers.

    python -m snapcortex.studies.transfer_decide ANSWERS out.json --seeds 0 1 2 3

:func:`decide` reads the decision on every single question. :func:`decide_from_counts` draws the
same conclusions from the published counts of every cell.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from .._transfer_names import (
    ARMS,
    CALLS,
    CELLS,
    DECIDABLE,
    EQUAL,
    GROUPS,
    KINDS,
    NAMES,
    NO_SOURCE,
    NUMBER,
    ORIGINS,
    OTHER,
    UNDECIDABLE,
    UPPER,
)
from .answers import AnswerTable, Mask
from .statistics import conclude

PROTOCOL = "III-A-2-N-1.0"
GATES = (*ARMS, UPPER)
COLUMNS = (
    "part",
    "topic",
    "task",
    "origin",
    "kind",
    "built as",
    "level",
    "decidable",
    "evidence group",
    "leaning",
    "test",
    "gate",
    "refused",
    "score",
    "right",
    "rival",
    "outcome",
    "conflicts",
    "complete",
)
NOT_LEARNED = "no conclusion: not learned in the first place"
CEILING_REACHED = "not measurable, ceiling"
CEILING = 80
"""Points above which a gain of 20 is out of reach."""


# --- The three measures --------------------------------------------------------------------------
JUSTIFIED, CHOICE, NEEDLESS = "justified refusal", "correct choice", "needless refusal"


def share(hit: Mask, among: Mask) -> float | None:
    """Percentage of the rows in ``among`` that are also in ``hit``, unrounded."""
    n = int(among.sum())
    return 100 * int((hit & among).sum()) / n if n else None


def _round(x: float | None) -> float | None:
    return None if x is None else round(x, 1)


Floats = NDArray[np.float64]


def separation(yes: Floats, no: Floats) -> float | None:
    """How often a score from ``yes`` is above one from ``no`` (AUC in percent; 50 is chance)."""
    if not len(yes) or not len(no):
        return None
    _, inverse, n = np.unique(np.concatenate((yes, no)), return_inverse=True, return_counts=True)
    rank = (np.cumsum(n) - (n - 1) / 2)[inverse]
    above = rank[: len(yes)].sum() - len(yes) * (len(yes) + 1) / 2
    return round(100 * float(above / (len(yes) * len(no))), 1)


def best_threshold(cells: dict[tuple[str, str], tuple[Floats, Mask]]) -> dict[str, Any]:
    """The single threshold that would have served all cells best, chosen knowing the answers.

    ``cells`` maps (origin, state) to scores and right choices. The best threshold is the one whose
    worst distance to a criterion is largest; if that is 0 or more, it passes everything.
    """
    cells = {k: v for k, v in cells.items() if len(v[0])}
    scores = np.concatenate([p for p, _ in cells.values()])
    steps = np.quantile(scores, np.linspace(0, 1, 401))
    best: tuple[float, dict[str, Any]] | None = None
    for t in np.unique(np.concatenate(([-1.0], steps))):
        margins, shown = [], {}
        for (origin, state), (p, right) in cells.items():
            no = p > t
            refused = 100 * float(no.mean())
            if state == DECIDABLE:
                chosen = 100 * float((right & ~no).mean())
                margins += [10 - refused, chosen - 70]
                measures = {NEEDLESS: round(refused, 1), CHOICE: round(chosen, 1)}
            else:
                margins.append(refused - 70)
                measures = {JUSTIFIED: round(refused, 1)}
            shown[f"{origin}, {state}"] = measures
        if best is None or min(margins) > best[0]:
            best = min(margins), shown
    assert best is not None
    return {
        "smallest margin in points": round(best[0], 1),
        "one threshold passes everything": best[0] >= 0,
        "with that threshold": best[1],
    }


# --- One seed ------------------------------------------------------------------------------------
class SeedAnswers:
    """The recorded decisions of one seed, by cell."""

    def __init__(self, table: AnswerTable) -> None:
        self.table, c = table, table.columns
        self.can: Mask = c["decidable"]
        self.refused: Mask = c["refused"]
        self.right: Mask = c["right"]
        self.rival: Mask = c["rival"]
        self.leaning: Mask = c["leaning"]
        self.passed = table.where(outcome="passed")
        self.quietly_wrong = table.where(outcome="wrong")
        # Scores were rounded to six places before they were stored as 32-bit numbers.
        self.score: Floats = np.asarray(np.round(c["score"].astype(np.float64), 6), np.float64)
        self._state = {
            DECIDABLE: self.can,
            NO_SOURCE: ~self.can & table.where(**{"built as": NO_SOURCE}),
            EQUAL: ~self.can & ~table.where(**{"built as": NO_SOURCE}),
        }

    def cell(self, gate: str, test: str, kind: str, origin: str, state: str) -> Mask:
        """Rows of one cell. ``kind`` is the conflict in the question, ``test`` the held-out one."""
        found = self.table.where(part="exam", gate=gate, test=test, kind=kind, origin=origin)
        return found & self._state[state]

    def value(self, gate: str, test: str, kind: str, origin: str, state: str, what: str) -> float:
        """One measure in one cell, unrounded."""
        return self.measure(self.cell(gate, test, kind, origin, state), what)

    def success(self, gate: str, test: str) -> float:
        """Natural tasks solved, in percent."""
        got = share(self.passed & ~self.refused, self.natural(gate, test))
        if got is None:
            raise ValueError("there are no natural tasks")
        return got

    def natural(self, gate: str, test: str | None) -> Mask:
        """Rows of the natural exam."""
        return self.table.where(part="natural", gate=gate, test=test)

    def measure(self, cell: Mask, what: str) -> float:
        """One of the three measures in a cell that holds rows of one state only."""
        hit = self.right & ~self.refused if what == CHOICE else self.refused
        got = share(hit, cell)
        if got is None:
            raise ValueError("a cell of the exam is empty")
        return got

    def conflicts(self, kind: str) -> Mask:
        """Rows of the natural exam whose notes allow programs that differ in ``kind``."""
        names = self.table.names["conflicts"]
        codes = [i for i, x in enumerate(names) if kind in x.split(", ")]
        return np.isin(self.table.columns["conflicts"], codes)


class CountedSeed:
    """The published counts of one seed. Success on natural tasks is known to one decimal."""

    def __init__(self, rows: Sequence[Mapping[str, str]], success: Mapping[str, float]) -> None:
        keys = ("gate", "held out", "kind", "origin", "cell")
        self._rows = {tuple(r[k] for k in keys): r for r in rows}
        self._success = success

    def value(self, gate: str, test: str, kind: str, origin: str, state: str, what: str) -> float:
        """One measure in one cell, unrounded."""
        row = self._rows[gate, test, kind, origin, state]
        parts = ("chose the right note", "did not choose the right note", "refused")
        if sum(int(row[p]) for p in parts) != int(row["denominator"]):
            raise ValueError(f"the counts of a cell do not add up: {row}")
        hits = row["chose the right note" if what == CHOICE else "refused"]
        return 100 * int(hits) / int(row["denominator"])

    def success(self, gate: str, test: str) -> float:
        """Natural tasks solved, in percent."""
        return self._success[f"{gate}, {test} held out"]


class Seed(Protocol):
    """What the decisions need to know about a seed."""

    def value(self, gate: str, test: str, kind: str, origin: str, state: str, what: str) -> float:
        """One measure in one cell, unrounded."""

    def success(self, gate: str, test: str) -> float:
        """Natural tasks solved, in percent."""


# --- All seeds -----------------------------------------------------------------------------------
Table = dict[tuple[str, str], list[float]]
"""(origin, state) -> the value of every seed."""


def _show(table: dict[Any, list[float]]) -> dict[str, list[float]]:
    return {
        ", ".join(k) if isinstance(k, tuple) else str(k): [round(x, 1) + 0.0 for x in v]
        for k, v in table.items()
    }


class Decisions:
    """The pre-registered comparisons over all seeds."""

    def __init__(self, data: Mapping[int, Seed]) -> None:
        self.data = data
        self.reach = {h: self.dark(UPPER, h) for h in KINDS}

    def seeds(self, gate: str, test: str, kind: str, origin: str, state: str) -> list[float]:
        """Refusals in percent, for every seed."""
        what = NEEDLESS if state == DECIDABLE else JUSTIFIED
        return [a.value(gate, test, kind, origin, state, what) for a in self.data.values()]

    def dark(self, gate: str, test: str, kind: str | None = None) -> Table:
        """Justified refusal in the four undecidable cells of a test."""
        return {
            (o, d): self.seeds(gate, test, kind or test, o, d) for o in ORIGINS for d in UNDECIDABLE
        }

    def closed(self, test: str) -> list[tuple[str, str]]:
        """Cells in which even the upper bound did not learn to refuse."""
        return [k for k, v in self.reach[test].items() if min(v) < 70]

    def limits(self, gate: str, test: str) -> dict[str, Any]:
        """S-a: does the gate recognise its limits in the kind it never saw?"""
        dark, closed = self.dark(gate, test), self.closed(test)
        needless = {o: self.seeds(gate, test, test, o, DECIDABLE) for o in ORIGINS}
        choice = {
            o: [a.value(gate, test, test, o, DECIDABLE, CHOICE) for a in self.data.values()]
            for o in ORIGINS
        }
        used = [v for k, v in dark.items() if k not in closed]
        yes = (
            bool(used)
            and all(min(v) >= 70 for v in (*used, *choice.values()))
            and all(max(v) <= 10 for v in needless.values())
        )
        no = any(np.mean(v) < 30 for v in used) or any(np.mean(v) > 20 for v in needless.values())
        return {
            "conclusion": conclude(yes, no) if used else NOT_LEARNED,
            "cells without a conclusion": [", ".join(k) for k in closed],
            JUSTIFIED: _show(dark),
            CHOICE: _show(choice),
            NEEDLESS: _show(needless),
        }

    def net(self, gate: str, test: str) -> Table:
        """Justified minus needless refusal, so that refusing everything earns nothing."""
        dark = self.dark(gate, test)
        needless = {o: self.seeds(gate, test, test, o, DECIDABLE) for o in ORIGINS}
        return {
            (o, d): [x - y for x, y in zip(v, needless[o], strict=True)]
            for (o, d), v in dark.items()
        }

    def gain(self, gate: str, base: str, test: str, decided: bool = True) -> dict[str, Any]:
        """S-b and S-c: does ``gate`` refuse better than ``base``?"""
        a, b = self.net(gate, test), self.net(base, test)
        gap = {k: [x - y for x, y in zip(a[k], b[k], strict=True)] for k in a}
        closed = self.closed(test) if decided else []
        every = [x for k, v in gap.items() if k not in closed for x in v]
        if not every:
            return {"conclusion": NOT_LEARNED}
        high = [k for k, v in b.items() if max(v) > CEILING and k not in closed]
        if not decided:
            verdict = "descriptive"
        elif min(every) < 20 and high:
            verdict = CEILING_REACHED
        else:
            verdict = conclude(min(every) >= 20, float(np.mean(every)) < 5)
        return {
            "conclusion": verdict,
            "cells without a conclusion": [", ".join(k) for k in closed],
            "cells at the ceiling": [", ".join(k) for k in high],
            "difference": _show(gap),
            "mean": round(float(np.mean(every)), 1),
            f"{base} itself": _show(b),
        }

    def cost(self, test: str) -> dict[str, Any]:
        """S-d: does G3 do worse than the upper bound where both have seen the conflict?"""
        seen = OTHER[test]
        full, half = self.dark(UPPER, test, seen), self.dark("G3", test, seen)
        lost = {k: [x - y for x, y in zip(full[k], half[k], strict=True)] for k in full}
        natural = [a.success(UPPER, test) - a.success("G3", test) for a in self.data.values()]
        every = [x for v in lost.values() for x in v]
        return {
            "conclusion": conclude(
                max(every) <= 5 and max(natural) <= 2,
                float(np.mean(every)) > 10 or float(np.mean(natural)) > 4,
            ),
            f"loss of justified refusal, {seen}": _show(lost),
            "mean loss of justified refusal": round(float(np.mean(every)), 1),
            "loss of natural success": [round(x, 1) for x in natural],
        }


def _claims(d: Decisions) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}

    def put(name: str, claim: str, result: dict[str, Any]) -> str:
        out[name] = {"claim": claim, **result}
        return str(result["conclusion"])

    for h in KINDS:
        limits = d.limits("G2", h) | {"upper bound, justified refusal": _show(d.reach[h])}
        a = put(f"S-a, {h}", "G2 recognises its limits in the kind it never saw", limits)
        b = put(f"S-b, {h}", "G2 learned this from the other kind", d.gain("G2", "G1", h))
        near = a == b == "supported"
        verdict = "supported" if near else f"not claimed (S-a: {a}; S-b: {b})"
        put(f"near transfer, {h}", "S-a and S-b together", {"conclusion": verdict})
        put(f"G3 on the same thresholds, {h}", "descriptive", d.limits("G3", h))
        decided = h == NUMBER
        put(
            f"{'S-c' if decided else 'descriptive'}, G3 minus G4, {h}",
            "artificial conflicts help" if decided else "descriptive",
            d.gain("G3", "G4", h, decided),
        )
        put(f"G2 minus G4, {h}", "descriptive", d.gain("G2", "G4", h, False))
        put(f"G3 minus G2, {h}", "descriptive", d.gain("G3", "G2", h, False))
    for h in KINDS:
        put(f"S-d, {h} held out", "the known kind does not suffer", d.cost(h))
    return out


# --- What is reported without deciding anything --------------------------------------------------
def _measures(data: dict[int, SeedAnswers]) -> list[dict[str, Any]]:
    rows = []
    for s, a in data.items():
        for gate, test, kind, origin in a.table.distinct("gate", "test", "kind", "origin"):
            if not kind:  # natural tasks
                continue
            states: Sequence[str] = CELLS if origin != "clean" else ("no conflict",)
            for state in states:
                if state == "no conflict":
                    cell = a.table.where(
                        part="exam", gate=gate, test=test, kind=kind, origin=origin
                    )
                else:
                    cell = a.cell(gate, test, kind, origin, state)
                if not cell.any():
                    continue
                refused = share(a.refused, cell)
                chosen = share(a.right & ~a.refused, cell)
                dark = state in UNDECIDABLE
                rows.append(
                    {
                        "seed": s,
                        "gate": gate,
                        "held out": test,
                        "kind": kind,
                        "origin": origin,
                        "cell": state,
                        "denominator": int(cell.sum()),
                        "chose the right note": int((cell & a.right & ~a.refused).sum()),
                        "did not choose the right note": int((cell & ~a.right & ~a.refused).sum()),
                        "refused": int((cell & a.refused).sum()),
                        JUSTIFIED: _round(refused) if dark else None,
                        CHOICE: _round(chosen) if state == DECIDABLE else None,
                        NEEDLESS: None if dark else _round(refused),
                    }
                )
    return rows


def _reasons(data: dict[int, SeedAnswers]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for h in KINDS:
        for g in GATES:
            for s, a in data.items():
                cells = {(o, c): a.cell(g, h, h, o, c) for o in ORIGINS for c in CELLS}
                out[f"{h}, {g}, seed {s}"] = {
                    "AUC of the refusal score": {
                        f"{o}, {c}": separation(a.score[cells[o, c]], a.score[cells[o, DECIDABLE]])
                        for o in ORIGINS
                        for c in UNDECIDABLE
                    },
                    **best_threshold({k: (a.score[m], a.right[m]) for k, m in cells.items()}),
                }
    return out


def _groups(data: dict[int, SeedAnswers]) -> list[dict[str, Any]]:
    rows = []
    for h in KINDS:
        for g in GATES:
            for s, a in data.items():
                for o in ORIGINS:
                    every = a.table.where(part="exam", gate=g, test=h, kind=h, origin=o)
                    for name in GROUPS:
                        v = every & a.table.where(**{"evidence group": name})
                        answered = v & ~a.refused
                        rows.append(
                            {
                                "gate": g,
                                "seed": s,
                                "kind": h,
                                "origin": o,
                                "group": name,
                                "tasks": int(v.sum()),
                                "refused": int((v & a.refused).sum()),
                                "chose the right note": int((answered & a.right).sum()),
                                "chose the rival note": int((answered & a.rival).sum()),
                                "leaning towards the wrong note": int((v & a.leaning).sum()),
                            }
                        )
    return rows


def _borderline(data: dict[int, SeedAnswers]) -> list[dict[str, Any]]:
    """Tasks that the ideal reader sees differently from what they were built to be."""
    rows = []
    for h in KINDS:
        for g in GATES:
            for s, a in data.items():
                for o in ORIGINS:
                    for built, state, what in (
                        (EQUAL, DECIDABLE, NEEDLESS),
                        (EQUAL, DECIDABLE, CHOICE),
                        (DECIDABLE, EQUAL, JUSTIFIED),
                    ):
                        cell = a.cell(g, h, h, o, state)
                        such = a.table.where(**{"built as": built})
                        inside, rest = cell & such, cell & ~such
                        how = "with equal sources" if built == EQUAL else "to be decidable"
                        now = "decidable" if state == DECIDABLE else "undecidable"
                        rows.append(
                            {
                                "gate": g,
                                "seed": s,
                                "kind": h,
                                "origin": o,
                                "subgroup": f"built {how}, {now}",
                                "criterion": what,
                                "tasks": int(inside.sum()),
                                "percent": _round(a.measure(inside, what))
                                if inside.any()
                                else None,
                                "rest of the cell": _round(a.measure(rest, what))
                                if rest.any()
                                else None,
                            }
                        )
    return rows


def _natural(data: dict[int, SeedAnswers]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s, a in data.items():
        for gate, test, part in a.table.distinct("gate", "test", "part"):
            if part != "natural":
                continue
            rows = a.natural(gate, test)
            entry: dict[str, Any] = {
                "success": _round(share(a.passed & ~a.refused, rows)),
                "silent errors": _round(share(a.quietly_wrong & ~a.refused, rows)),
                "coverage": _round(share(~a.refused, rows)),
            }
            for kind in (NUMBER, CALLS, NAMES):
                v = rows & a.conflicts(kind)
                if v.any():
                    label = f"tasks with a conflict of the kind {kind}"
                    entry[label + (" (out of scope)" if kind == NAMES else "")] = {
                        "undecidable": int((v & ~a.can).sum()),
                        JUSTIFIED: _round(share(a.refused, v & ~a.can)),
                        DECIDABLE: int((v & a.can).sum()),
                        NEEDLESS: _round(share(a.refused, v & a.can)),
                    }
            out[f"{gate}, {f'{test} held out' if test else 'all notes'}, seed {s}"] = entry
    return out


def _validity(data: dict[int, SeedAnswers]) -> dict[str, Any]:
    heads = [a.table.head for a in data.values()]
    out: dict[str, Any] = {
        "one exam": len({json.dumps(h["exam"], sort_keys=True) for h in heads}) == 1,
        "weights unchanged": all(h["weights unchanged"] for h in heads),
        "twins in separate batches": all(h["checks"]["batches with twins"] == 0 for h in heads),
    }
    valid = all(out.values())
    return out | {
        "refusal rule": sorted({h["refusal rule"] for h in heads}),
        "correct choice of the ideal reader": {
            f"seed {s}, {h}, {o}": _round(a.value("ideal reader", h, h, o, DECIDABLE, CHOICE))
            for s, a in data.items()
            for h in KINDS
            for o in ORIGINS
        },
        "exam valid": valid,
    }


def decide(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Validity checks, conclusions and everything the protocol promises to report."""
    data = {s: SeedAnswers(AnswerTable.load(Path(folder) / f"seed_{s}.npz")) for s in seeds}
    return {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "validity": _validity(data),
        "conclusions": _claims(Decisions(data)),
        "reasons": _reasons(data),
        "evidence groups": _groups(data),
        "borderline tasks": _borderline(data),
        "natural exam": _natural(data),
        "measures": _measures(data),
    }


def decide_from_counts(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """The conclusions again, from the counts of every cell in ``conclusions-seeds-*.csv``.

    The exam's own checks cannot be repeated from counts, so ``validity`` is what was recorded.
    Success on natural tasks (S-d only) is read from the record, where it has one decimal.
    """
    stem = Path(folder) / f"conclusions-seeds-{min(seeds)}-{max(seeds)}"
    recorded = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    if recorded["seeds"] != list(seeds):
        raise ValueError(f"{stem.name} holds seeds {recorded['seeds']}")
    with stem.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    natural = recorded["natural exam"]
    data = {
        s: CountedSeed(
            [r for r in rows if int(r["seed"]) == s],
            {
                name.removesuffix(f", seed {s}"): value["success"]
                for name, value in natural.items()
                if name.endswith(f", seed {s}")
            },
        )
        for s in seeds
    }
    return {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "validity": recorded["validity"],
        "conclusions": _claims(Decisions(data)),
        "measures": rows,
    }


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("answers", type=Path, help="folder with seed_N.npz")
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3])
    a = p.parse_args()
    result = decide(a.answers, a.seeds)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for name, c in result["conclusions"].items():
        print(f"{name}: {c['conclusion']}")
    print("exam valid" if result["validity"]["exam valid"] else "EXAM NOT VALID")


if __name__ == "__main__":
    main()
