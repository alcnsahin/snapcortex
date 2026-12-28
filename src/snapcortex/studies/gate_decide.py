"""Study III-A, protocol III-A-1.0: from recorded answers to conclusions.

The criteria were written before any gate was trained. "Forced" ignores the gate's refusals and
scores the program written with the notes it picked; "free" applies them. The three levels of
reliability (5%, 30%, 50%) are never averaged.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .answers import AnswerTable, Mask
from .statistics import (
    BySeed,
    Span,
    average,
    common_topics,
    conclude,
    difference,
    span,
    to_json,
)

PROTOCOL = "III-A-1.0"
LEVELS = (5, 30, 50)
CONFLICTS = ("rule", "function")
MAIN = "record+links"
COLUMNS = (
    "coder",
    "gate",
    "topic",
    "task",
    "kind",
    "level",
    "refused",
    "outcome",
    "choice",
    "sent",
    "notes",
    "needed",
    "needed sent",
    "solvable",
)


class GateAnswers:
    """One seed's answers with the masks every measure needs."""

    def __init__(self, table: AnswerTable, solvable: str = "solvable") -> None:
        self.table = table
        won, silent = table.where(outcome="passed"), table.where(outcome="wrong")
        self.refused: Mask = table.columns["refused"]
        self.won, self.free = won, won & ~self.refused
        self.quiet_forced, self.quiet = silent, silent & ~self.refused
        self.can: Mask = table.columns[solvable]
        self.right = table.where(choice="right")
        self.chose = self.right | table.where(choice="rival")
        needed = table.columns["needed"].astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            self.lost: NDArray[Any] = 1 - table.columns["needed sent"] / needed

    def measures(self, mask: Mask) -> dict[str, float | None]:
        """Every descriptive measure for one group of answers."""
        t, no, can = self.table, self.refused, self.can
        needed = int(t.columns["needed"][mask].sum())
        sent = int(t.columns["needed sent"][mask].sum())
        return {
            "tasks": int(mask.sum()),
            "success (free)": t.rate(mask, self.free),
            "silent errors (free)": t.rate(mask, self.quiet),
            "silent errors per answer": t.rate(mask & ~no, self.quiet_forced),
            "coverage": t.rate(mask, ~no),
            "selective accuracy": t.rate(mask & ~no, self.won),
            "refused": t.rate(mask, no),
            "needless refusals": t.rate(mask & can, no),
            "justified refusals": t.rate(mask & ~can, no),
            "success (forced)": t.rate(mask, self.won),
            "silent errors (forced)": t.rate(mask, self.quiet_forced),
            "selection accuracy": t.rate(mask & self.chose, self.right),
            "knowledge lost": round(100 * (1 - sent / needed), 1) if needed else None,
            "mean notes": round(float(np.mean(t.columns["notes"][mask])), 1),
        }


def decide(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Validity checks, conclusions and per-seed measures."""
    data = {s: GateAnswers(AnswerTable.load(Path(folder) / f"seed_{s}.npz")) for s in seeds}

    def table(
        gate: str,
        kind: str,
        level: object,
        what: str,
        coder: str = "C1",
        only: Callable[[GateAnswers], Mask] | None = None,
    ) -> BySeed:
        out = {}
        for s, a in data.items():
            mask = a.table.where(coder=coder, gate=gate, kind=kind, level=level)
            if only is not None:
                mask = mask & only(a)
            out[s] = a.table.by_topic(mask, getattr(a, what))
        return out

    def chose(a: GateAnswers) -> Mask:
        return a.chose

    def can(a: GateAnswers) -> Mask:
        return a.can

    def seed_rates(
        gate: str, kind: str, level: object, what: str, only: Callable[[GateAnswers], Mask]
    ) -> list[float]:
        out = []
        for a in data.values():
            mask = a.table.where(coder="C1", gate=gate, kind=kind, level=level) & only(a)
            out.append(a.table.rate(mask, getattr(a, what)) or 0.0)
        return out

    def selection(gate: str, kind: str, level: object) -> Span:
        s = span(common_topics(table(gate, kind, level, "right", only=chose)))
        return Span(s.mean, s.low, s.high, seed_rates(gate, kind, level, "right", chose))

    def both(gate: str, kind: str, level: object, what: str) -> BySeed:
        return average([table(gate, f"{kind} {c}", level, what) for c in CONFLICTS])

    def natural(gate: str, what: str) -> BySeed:
        return table(gate, "natural", None, what)

    c: dict[str, dict[str, Any]] = {}
    up = span(difference(natural(MAIN, "free"), natural("no gate", "free")))
    down = span(difference(natural("no gate", "quiet"), natural(MAIN, "quiet")))
    w = span(table(MAIN, "natural", None, "refused", only=can))
    waste = Span(w.mean, w.low, w.high, seed_rates(MAIN, "natural", None, "refused", can))
    picks = {f"foreign {x}": selection(MAIN, f"foreign {x}", "present") for x in CONFLICTS}
    floor = min(p.worst for p in picks.values())
    c["A-a"] = {
        "claim": "The gate improves decisions with information the brain cannot use by itself",
        "conclusion": conclude(
            up.worst >= 10 and down.worst >= 4 and waste.largest <= 5 and floor >= 70,
            up.mean < 3 or down.mean < 1 or waste.mean > 10,
        ),
        "gain in success": up,
        "drop in silent errors": down,
        "needless refusals": waste,
        "selection accuracy": picks,
    }
    versus = {
        g: {
            "difference in success": span(difference(natural(MAIN, "free"), natural(g, "free"))),
            "difference in silent errors": span(
                difference(natural(g, "quiet"), natural(MAIN, "quiet"))
            ),
        }
        for g in ("cluster", "cluster+signal")
    }
    flat = [v for d in versus.values() for v in d.values()]
    c["A-b"] = {
        "claim": "Learning beats the simple rule that keeps the largest linked group",
        "conclusion": conclude(min(v.worst for v in flat) >= 3, min(v.mean for v in flat) < 1),
    } | versus

    outdated: list[tuple[str, object]] = [("outdated", q) for q in LEVELS]

    def source(
        claim: str, gate: str, kind: str, level: object, others: Sequence[tuple[str, object]]
    ) -> dict[str, Any]:
        """A source must solve the conflict it exposes and leave the other one alone."""
        d = span(difference(both(gate, kind, level, "won"), both("notes", kind, level, "won")))
        p = {x: selection(gate, f"{kind} {x}", level) for x in CONFLICTS}
        o = {
            f"{k} {q}": span(difference(both(gate, k, q, "won"), both("notes", k, q, "won")))
            for k, q in others
        }
        yes = (
            d.worst >= 25
            and min(v.worst for v in p.values()) >= 70
            and max(v.mean for v in o.values()) <= 5
        )
        return {
            "claim": claim,
            "conclusion": conclude(yes, d.mean < 10),
            "gain in success (forced)": d,
            "selection accuracy": p,
            "gain on conflicts it should not solve": o,
        }

    c["A-c1"] = source("The tag exposes foreign notes", "tag", "foreign", "present", outdated)
    for q in LEVELS:
        claim = f"The record exposes outdated notes that succeed {q}% of the time"
        c[f"A-c2, {q}%"] = source(claim, "record", "outdated", q, [("foreign", "present")])
    c["A-c3"] = source("Links expose foreign notes", "links", "foreign", "present", outdated)

    def limits(gate: str, conflicts: Sequence[str], level: int) -> Span:
        """Refusals when the sources are gone minus refusals when they are there."""
        return span(
            average(
                [
                    difference(
                        table(gate, f"{k} {x}", "absent", "refused"),
                        table(gate, f"{k} {x}", "present" if k == "foreign" else level, "refused"),
                    )
                    for k in ("foreign", "outdated")
                    for x in conflicts
                ]
            )
        )

    d = {f"{q}%": limits(MAIN, CONFLICTS, q) for q in LEVELS}
    c["A-d"] = {
        "claim": "The gate knows when its sources are not enough",
        "conclusion": conclude(
            min(v.worst for v in d.values()) >= 50, min(v.mean for v in d.values()) < 20
        ),
    } | d
    e = {
        **{
            f"trained on rules, tested on functions, {q}%": limits(f"{MAIN}/rule", ["function"], q)
            for q in LEVELS
        },
        **{
            f"trained on functions, tested on rules, {q}%": limits(f"{MAIN}/function", ["rule"], q)
            for q in LEVELS
        },
    }
    c["A-e"] = {
        "claim": "Knowing the limits transfers to a kind of conflict never trained on",
        "conclusion": conclude(
            min(v.worst for v in e.values()) >= 30, min(v.mean for v in e.values()) < 10
        ),
    } | e

    def rule_limits(gate: str) -> BySeed:
        return difference(
            table(gate, "foreign rule", "absent", "refused"),
            table(gate, "resolvable rule", "absent", "refused"),
        )

    f = span(difference(rule_limits("notes+state"), rule_limits("notes")))
    c["A-f"] = {
        "claim": "The brain's own inner state helps to know the limits",
        "conclusion": conclude(f.worst >= 10, f.mean < 3),
        "difference in knowledge of limits": f,
        "notes": span(rule_limits("notes")),
        "notes+state": span(rule_limits("notes+state")),
    }
    loss = span(
        difference(table("no gate", "clean", None, "free"), table(MAIN, "clean", None, "free"))
    )
    lost = span(table(MAIN, "clean", None, "lost"))
    c["A-g"] = {
        "claim": "The gate costs nothing on tasks without a conflict",
        "conclusion": conclude(
            loss.largest <= 3 and lost.largest <= 2, loss.mean > 6 or lost.mean > 5
        ),
        "loss of success on clean tasks": loss,
        "knowledge lost": lost,
    }

    blind: list[tuple[str, Sequence[tuple[str, object]]]] = [
        ("notes", [("foreign", "present"), *outdated]),
        ("record", [("foreign", "present")]),
        ("tag", outdated),
        ("links", outdated),
    ]
    leak = {}
    for gate, conditions in blind:
        for kind, level in conditions:
            for x in CONFLICTS:
                t = {}
                for s, a in data.items():
                    right = a.table.where(sent="right")
                    mask = a.table.where(coder="C1", gate=gate, kind=f"{kind} {x}", level=level)
                    t[s] = a.table.by_topic(mask & (right | a.table.where(sent="rival")), right)
                leak[f"{gate}, {kind} {x} {level}"] = span(t)
    heads = {s: a.table.head for s, a in data.items()}
    twins = [v["batches with twins"] for h in heads.values() for v in h["checks"].values()]
    valid = {
        "one exam": len({json.dumps(h["exam"], sort_keys=True) for h in heads.values()}) == 1,
        "weights frozen": all(h["weights unchanged"] for h in heads.values()),
        "checks per seed": {s: h["checks"] for s, h in heads.items()},
        "no leak: sending the right note when blind stays at chance": leak,
        "refusal thresholds": {s: h["thresholds"] for s, h in heads.items()},
    }
    valid["exam valid"] = bool(
        valid["one exam"]
        and valid["weights frozen"]
        and not any(twins)
        and all(v.low <= 55 for v in leak.values())
    )
    first = next(iter(data.values())).table
    names, kinds = first.distinct("coder", "gate"), first.distinct("kind", "level")
    measures, shown = [], {}
    for coder, gate in names:
        for s, a in data.items():
            for kind, level in kinds:
                mask = a.table.where(coder=coder, gate=gate, kind=kind, level=level)
                row = {"coder": coder, "gate": gate, "seed": s, "kind": kind, "level": level}
                measures.append(row | a.measures(mask))
        shown[f"{coder}, {gate}"] = {
            "success": span(table(gate, "natural", None, "free", coder)),
            "silent errors": span(table(gate, "natural", None, "quiet", coder)),
            "needless refusals": span(table(gate, "natural", None, "refused", coder, can)),
        }
    out: dict[str, Any] = to_json(
        {
            "protocol": PROTOCOL,
            "seeds": list(seeds),
            "validity": valid,
            "conclusions": c,
            "natural exam": shown,
            "measures": measures,
        }
    )
    return out
