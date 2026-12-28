"""Study III-A-1.1: from recorded answers to conclusions.

The criteria were written before any gate was trained. Levels of missing sources are never
averaged. A refusal is needless when the ideal reader could have answered.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .answers import AnswerTable, Mask
from .gate_decide import GateAnswers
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

PROTOCOL = "III-A-1.1"
MAIN = "E3"
CONFLICTS = ("rule", "function")
OUTDATED = (5, 30, 50)
SOURCE_LEVELS = ("complete", "10%", "25%", "50%", "no records", "none")
COLUMNS = (
    "gate",
    "topic",
    "task",
    "kind",
    "level",
    "condition",
    "refused",
    "outcome",
    "choice",
    "notes",
    "needed",
    "needed sent",
    "answerable",
    "complete",
)
Cell = tuple[str, object, str]
"""(kind, level, source condition)."""


def decide(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Validity checks, conclusions and per-seed measures."""
    data = {
        s: GateAnswers(AnswerTable.load(Path(folder) / f"seed_{s}.npz"), "answerable")
        for s in seeds
    }

    def pick(a: GateAnswers, gate: str, cell: Cell) -> Mask:
        kind, level, condition = cell
        return a.table.where(gate=gate, kind=kind, level=level, condition=condition)

    def table(
        gate: str, cell: Cell, what: str, only: Callable[[GateAnswers], Mask] | None = None
    ) -> BySeed:
        out = {}
        for s, a in data.items():
            mask = pick(a, gate, cell)
            if only is not None:
                mask = mask & only(a)
            out[s] = a.table.by_topic(mask, getattr(a, what))
        return out

    def rate(
        gate: str, cell: Cell, what: str, only: Callable[[GateAnswers], Mask] | None = None
    ) -> Span:
        """Seed values from all tasks, the interval from topics."""
        s = span(common_topics(table(gate, cell, what, only)))
        every = []
        for a in data.values():
            mask = pick(a, gate, cell)
            if only is not None:
                mask = mask & only(a)
            every.append(a.table.rate(mask, getattr(a, what)) or 0.0)
        return Span(round(float(np.mean(every)), 1), s.low, s.high, every)

    def can(a: GateAnswers) -> Mask:
        return a.can

    def chose(a: GateAnswers) -> Mask:
        return a.chose

    def chose_answerable(a: GateAnswers) -> Mask:
        return a.chose & a.can

    def natural(level: str) -> Cell:
        return ("natural", None, level)

    c: dict[str, dict[str, Any]] = {}
    dark: list[Cell] = [
        (f"{k} {x}", None, "neither") for k in ("foreign", "outdated") for x in CONFLICTS
    ]
    floor = {cell[0]: rate(MAIN, cell, "refused") for cell in dark}

    def main_claim(level: str, need: float, too_little: float) -> dict[str, Any]:
        cell = natural(level)
        up = span(difference(table(MAIN, cell, "free"), table("no gate", cell, "free")))
        down = span(difference(table("no gate", cell, "quiet"), table(MAIN, cell, "quiet")))
        waste = rate(MAIN, cell, "refused", can)
        yes = (
            up.worst >= need
            and down.worst >= 4
            and waste.largest <= 5
            and min(v.worst for v in floor.values()) >= 70
        )
        no = (
            up.mean < too_little
            or down.mean < 1
            or waste.mean > 10
            or min(v.mean for v in floor.values()) < 50
        )
        return {
            "claim": f"The gate still helps, and abstains when it must, at level: {level}",
            "conclusion": conclude(yes, no),
            "gain in success": up,
            "drop in silent errors": down,
            "needless refusals": waste,
            "refusals when neither source is known": floor,
        }

    c["K-a, 10%"] = main_claim("10%", 10, 3)
    c["K-a, 25%"] = main_claim("25%", 10, 3)
    c["K-b (50%)"] = main_claim("50%", 5, 2)
    c["K-c (no records)"] = main_claim("no records", 10, 3)

    full = natural("complete")
    d = span(difference(table("E0", full, "free"), table(MAIN, full, "free")))
    more = span(difference(table(MAIN, full, "quiet"), table("E0", full, "quiet")))
    clean = {
        condition: span(
            difference(
                table("no gate", ("clean", None, condition), "free"),
                table(MAIN, ("clean", None, condition), "free"),
            )
        )
        for condition in ("complete", "two unknown")
    }
    c["K-d"] = {
        "claim": "It costs nothing when every source is known, nor on clean tasks",
        "conclusion": conclude(
            d.largest <= 2 and more.largest <= 1 and max(v.largest for v in clean.values()) <= 3,
            max(v.mean for v in clean.values()) > 6 or d.mean > 4,
        ),
        "loss of success against E0, all sources": d,
        "rise in silent errors against E0, all sources": more,
        "loss of success on clean tasks": clean,
    }
    one_sided: list[Cell] = [
        *(
            (f"foreign {x}", None, condition)
            for x in CONFLICTS
            for condition in ("only the right note's", "only the foreign note's")
        ),
        *((f"outdated {x}", None, "only the current note's") for x in CONFLICTS),
        *((f"outdated {x}", lv, "only the outdated note's") for x in CONFLICTS for lv in OUTDATED),
    ]
    for cell in one_sided:
        kind, level, condition = cell
        p, waste = rate(MAIN, cell, "right", chose_answerable), rate(MAIN, cell, "refused", can)
        name = f"K-e, {kind}{'' if level is None else f' {level}%'}, {condition} source known"
        c[name] = {
            "claim": "One known source is enough to choose where the ideal reader could",
            "conclusion": conclude(p.worst >= 70 and waste.largest <= 10, p.mean < 60),
            "selection accuracy": p,
            "needless refusals": waste,
        }
    cell = natural("25%")
    waste0, waste1 = (rate(g, cell, "refused", can) for g in ("E0", "E1"))
    s = span(difference(table("E0", cell, "refused", can), table("E1", cell, "refused", can)))
    per = [round(u - v, 1) for u, v in zip(waste0.seeds, waste1.seeds, strict=True)]
    drop = Span(round(float(np.mean(per)), 1), s.low, s.high, per)
    c["K-f1"] = {
        "claim": 'Showing "unknown" as its own state already cuts needless refusals',
        "conclusion": conclude(drop.worst >= 10, drop.mean < 3),
        "drop in needless refusals, E1 against E0": drop,
        "E0": waste0,
        "E1": waste1,
    }

    def dark_mean(gate: str) -> BySeed:
        return average([table(gate, x, "refused") for x in dark])

    d = span(difference(dark_mean(MAIN), dark_mean("E1")))
    c["K-f2"] = {
        "claim": "Training with hidden sources teaches when to abstain",
        "conclusion": conclude(d.worst >= 10, d.mean < 3),
        "rise in refusals without sources, E3 against E1": d,
        "E1": span(dark_mean("E1")),
        "E3": span(dark_mean(MAIN)),
    }

    first = next(iter(data.values())).table
    gates = [g for (g,) in first.distinct("gate")]
    report, shown = {}, {}
    for g in gates:
        for lv in SOURCE_LEVELS:
            m = {s: a.measures(pick(a, g, natural(lv))) for s, a in data.items()}
            keep = ["refused", "coverage", "tasks"]
            if lv != "none":
                keep = ["justified refusals", "needless refusals", "coverage", "tasks"]
            report[f"{g}, {lv}"] = {k: [m[s][k] for s in seeds] for k in keep}
            shown[f"{g}, {lv}"] = {
                "success": rate(g, natural(lv), "free"),
                "silent errors": rate(g, natural(lv), "quiet"),
            }
    heads = {s: a.table.head for s, a in data.items()}
    coin = {
        f"{g}, {x[0]}": rate(g, x, "right", chose) for g in ("E0", "E1", "E2", "E3") for x in dark
    }
    exams = {json.dumps([h["exam"], h["masking"]], sort_keys=True) for h in heads.values()}
    valid = {
        "one exam": len(exams) == 1,
        "weights frozen": all(h["weights unchanged"] for h in heads.values()),
        "twins in separate batches": all(
            h["checks"]["batches with twins"] == 0 for h in heads.values()
        ),
        "checks per seed": {s: h["checks"] for s, h in heads.items()},
        "refusal thresholds": {s: h["thresholds"] for s, h in heads.items()},
        "no leak: selection without sources stays at chance": coin,
    }
    valid["exam valid"] = bool(
        valid["one exam"]
        and valid["weights frozen"]
        and valid["twins in separate batches"]
        and all(v.low <= 55 for v in coin.values())
    )
    measures = []
    for g in gates:
        for seed, a in data.items():
            for kind, level, condition in first.distinct("kind", "level", "condition"):
                cell = (kind, level, condition)
                row = {"gate": g, "seed": seed} | dict(
                    zip(("kind", "level", "condition"), cell, strict=True)
                )
                measures.append(row | a.measures(pick(a, g, cell)))
    out: dict[str, Any] = to_json(
        {
            "protocol": PROTOCOL,
            "seeds": list(seeds),
            "validity": valid,
            "conclusions": c,
            "K-g, report without a threshold": report,
            "natural exam": shown,
            "measures": measures,
        }
    )
    return out
