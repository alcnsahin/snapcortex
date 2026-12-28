"""Study III-C, protocol III-1.0: from recorded answers to conclusions.

The criteria were written before any training. "Forced" ignores the decision to abstain, "free"
applies it.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .answers import AnswerTable, Mask, percent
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

PROTOCOL = "III-1.0"
ARMS = ("C0", "C1", "C1-function", "C1-rule")
MAIN, PACKS = "compressed", "packs"
CUT = 0.5
COLUMNS = ("exam", "topic", "task", "kind", "outcome", "choice", "lacking", "firmness")


class _Answers:
    """One arm and seed with the masks every measure needs."""

    def __init__(self, table: AnswerTable) -> None:
        self.table = table
        self.won = table.where(outcome="passed")
        self.silent = table.where(outcome="wrong")
        self.refused = table.columns["lacking"] > CUT
        self.right = table.where(choice="right")
        self.chose = self.right | table.where(choice="rival")

    def measures(self, mask: Mask) -> dict[str, float | None]:
        """Every descriptive measure for one group of answers."""
        t, no = self.table, self.refused
        had_choice = mask & ~t.where(choice=None)
        return {
            "tasks": int(mask.sum()),
            "success (forced)": t.rate(mask, self.won),
            "silent errors (forced)": t.rate(mask, self.silent),
            "selection accuracy": t.rate(mask & self.chose, self.right),
            "strict selection accuracy": t.rate(had_choice, self.right),
            "mixed selection": t.rate(had_choice, t.where(choice="mixed")),
            "abstained": t.rate(mask, no),
            "coverage": t.rate(mask, ~no),
            "selective accuracy": t.rate(mask & ~no, self.won),
            "success (free)": t.rate(mask, self.won & ~no),
            "silent errors (free)": t.rate(mask, self.silent & ~no),
        }


def decide(folder: str | Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Validity checks, conclusions, threshold curves and per-seed measures."""
    src = Path(folder)
    data = {(a, s): _Answers(AnswerTable.load(src / f"{a}_{s}.npz")) for a in ARMS for s in seeds}
    base = _Answers(AnswerTable.load(src / "B0.npz"))

    def table(arm: str, kind: str, what: str, exam: str = MAIN) -> BySeed:
        out = {}
        for s in seeds:
            a = data[arm, s]
            mask = a.table.where(exam=exam, kind=kind)
            if what == "right":
                mask = mask & a.chose
            out[s] = a.table.by_topic(mask, getattr(a, what))
        return out

    def selection(arm: str, kind: str) -> Span:
        """Selection accuracy: seed values from all tasks, the interval from topics."""
        s = span(common_topics(table(arm, kind, "right")))
        every = []
        for seed in seeds:
            a = data[arm, seed]
            mask = a.table.where(exam=MAIN, kind=kind) & a.chose
            every.append(a.table.rate(mask, a.right) or 0.0)
        return Span(s.mean, s.low, s.high, every)

    def limits(arm: str, what: str) -> BySeed:
        """Knowing one's limits: abstaining when unresolvable minus when resolvable."""
        return difference(
            table(arm, f"{what}-unresolvable", "refused"),
            table(arm, f"{what}-resolvable", "refused"),
        )

    def gain(arm: str, kind: str) -> Span:
        return span(difference(table(arm, kind, "won"), table("C0", kind, "won")))

    rule, function = "rule-resolvable", "function-resolvable"
    c: dict[str, dict[str, Any]] = {}

    g, p = gain("C1", rule), selection("C1", rule)
    c["C-a"] = {
        "claim": "Conflict training teaches choosing the right rule",
        "conclusion": conclude(g.worst >= 20 and p.worst >= 70, g.mean < 10 or p.low <= 50),
        "C1 minus C0, forced success": g,
        "C1 selection accuracy": p,
        "C0 selection accuracy": selection("C0", rule),
    }
    g = span(difference(table("C1", "clean", "won"), table("C1", rule, "won")))
    c["C-b"] = {
        "claim": "Training alone closes the gap to tasks without a conflict",
        "conclusion": conclude(g.mean <= 10, g.mean > 20),
        "C1 clean minus resolvable rule": g,
    }
    g, h = (
        span(difference(table("C0", "clean", "won", e), table("C1", "clean", "won", e)))
        for e in (MAIN, PACKS)
    )
    n = span(table("C1", "clean", "refused"))
    worst = max(g.mean, h.mean)
    c["C-c"] = {
        "claim": "It costs nothing on tasks without a conflict",
        "conclusion": conclude(worst <= 3 and n.mean <= 5, worst > 6 or n.mean > 10),
        "C0 minus C1, clean": g,
        "C0 minus C1, 24 older packs": h,
        "C1 needless refusals on clean tasks": n,
    }
    g, p = gain("C1-function", rule), selection("C1-function", rule)
    c["C-d1"] = {
        "claim": "Training on function conflicts transfers to rule conflicts",
        "conclusion": conclude(g.worst >= 15 and p.worst >= 65, g.mean < 5),
        "C1-function minus C0, on rules": g,
        "selection accuracy": p,
    }
    g = gain("C1-rule", function)
    c["C-d2"] = {
        "claim": "Training on rule conflicts transfers to function conflicts",
        "conclusion": conclude(g.worst >= 10, g.mean < 3),
        "C1-rule minus C0, on functions": g,
        "selection accuracy": selection("C1-rule", function),
    }
    x, y = limits("C1", "rule"), limits("C1", "function")
    g = span(average([x, y]))
    c["C-e"] = {
        "claim": "The brain learns when the notes are not enough",
        "conclusion": conclude(g.worst >= 50, g.mean < 20),
        "C1 knowledge of limits, mean of both kinds": g,
        "on rules": span(x),
        "on functions": span(y),
    }
    a, b = span(limits("C1-rule", "function")), span(limits("C1-function", "rule"))
    c["C-f"] = {
        "claim": "Knowing the limits transfers to the other kind of conflict",
        "conclusion": conclude(min(a.worst, b.worst) >= 30, min(a.mean, b.mean) < 10),
        "C1-rule, on functions": a,
        "C1-function, on rules": b,
        "for comparison: C0, on functions": span(limits("C0", "function")),
        "for comparison: C0, on rules": span(limits("C0", "rule")),
    }

    heads = {"B0": base.table.head, **{f"{a}_{s}": v.table.head for (a, s), v in data.items()}}
    leak = {
        f"{arm}, {k}": selection(arm, f"{k}-unresolvable")
        for arm in ARMS
        for k in ("rule", "function")
    }
    valid = {
        "one exam": len({h["exam"] for h in heads.values()}) == 1,
        "weights frozen": all(h["weights unchanged"] for h in heads.values()),
        "twins in separate batches": all(h["batches with twins"] == 0 for h in heads.values()),
        "same answer when asked alone": {k: h["same when alone"] for k, h in heads.items()},
        "no leak: selection when unresolvable stays at chance": leak,
    }
    valid["exam valid"] = bool(
        valid["one exam"]
        and valid["weights frozen"]
        and valid["twins in separate batches"]
        and all(v.low <= 55 for v in leak.values())
    )
    measures = []
    kinds = sorted(base.table.distinct("exam", "kind"))
    groups = [("B0", None, base), *((arm, s, v) for (arm, s), v in data.items())]
    for name, seed, answers in groups:
        for exam, kind in kinds:
            row = {"arm": name, "seed": seed, "exam": exam, "kind": kind}
            measures.append(row | answers.measures(answers.table.where(exam=exam, kind=kind)))
        row = {"arm": name, "seed": seed, "exam": "natural", "kind": "ALL"}
        measures.append(row | answers.measures(answers.table.where(exam="natural")))
    result = {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "validity": valid,
        "conclusions": c,
        "curves": _curves(base, data, seeds),
        "measures": measures,
    }
    out: dict[str, Any] = to_json(result)
    return out


def _curves(
    base: _Answers, data: dict[tuple[str, int], _Answers], seeds: Sequence[int]
) -> dict[str, Any]:
    """How well a score separates resolvable from unresolvable conflicts, and accuracy by
    coverage. Descriptive only."""
    out: dict[str, Any] = {}
    for arm in ("B0", *ARMS):
        parts = [base] if arm == "B0" else [data[arm, s] for s in seeds]
        for key in ("firmness",) if arm == "B0" else ("lacking", "firmness"):
            score, won, unresolvable = [], [], []
            for a in parts:
                hard = a.table.where(kind="rule-unresolvable") | a.table.where(
                    kind="function-unresolvable"
                )
                easy = a.table.where(kind="rule-resolvable") | a.table.where(
                    kind="function-resolvable"
                )
                mask = a.table.where(exam=MAIN) & (hard | easy)
                v = a.table.columns[key][mask]
                score.append(v if key == "lacking" else -v)
                won.append(a.won[mask])
                unresolvable.append(hard[mask])
            v, ok, no = (np.concatenate(x) for x in (score, won, unresolvable))
            negatives = np.sort(v[~no])
            below = np.searchsorted(negatives, v[no], "left")
            upto = np.searchsorted(negatives, v[no], "right")
            auc = float(np.mean(below + upto)) / 2 / len(negatives)
            order = np.argsort(v, kind="stable")
            out[f"{arm}, {key}"] = {
                "AUC": round(auc, 3),
                "selective accuracy by coverage": {
                    f"{q}%": percent(ok[order[: max(1, len(order) * q // 100)]])
                    for q in (10, 25, 50, 75, 90, 100)
                },
            }
    return out
