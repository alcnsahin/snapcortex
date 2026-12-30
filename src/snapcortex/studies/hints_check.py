"""Study III-B: the check that had to be passed before the freeze, and was not.

144 measures: two seeds, two origins of the rival and four criteria, for both writings of four
hints, each in the setting it was learned in, and for the gate without a hint in its own setting.
Every measure has to pass on its own, without rounding. One miss ends the version.

Passing would only have shown that a hint can be learned where it is taught. Whether it carries over
to another setting, whether the gate can do without it and whether another writing works after
practice were questions for the main experiment, which never started.

    python -m snapcortex.studies.hints_check results/III-B/answers check.json

Needs NumPy only.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np

from .._factor_names import N_OLD, SETTINGS
from .._transfer_names import CELLS, DECIDABLE, EQUAL, GROUPS, NO_SOURCE, ORIGINS
from .answers import AnswerTable, Mask
from .transfer_decide import CHOICE, NEEDLESS

PROTOCOL, SEEDS = "III-B-0.2", (100, 101)
LESSONS = SETTINGS[:4]
NO_HINT, WRITINGS = "none", ("first writing", "second writing")
STATES = ((N_OLD, NO_HINT), *((lesson, w) for lesson in LESSONS for w in WRITINGS))
"""(setting, hint): everything the gate was asked. A hint was asked in its own lesson only."""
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
    "hint",
    "refused",
    "score",
    "right",
    "rival",
)
PASSED = "passed: a separate approval is needed before the freeze"
FAILED = "failed: the version is not frozen and nothing in it is changed"


def passes(criterion: str, rate: Fraction) -> bool:
    """The thresholds of III-A-3: at most 10% needless refusal, at least 70% of the rest."""
    return rate <= Fraction(10, 100) if criterion == NEEDLESS else rate >= Fraction(70, 100)


def _cells(table: AnswerTable) -> dict[str, Mask]:
    can, unknown = table.columns["decidable"], table.where(**{"built as": NO_SOURCE})
    return {DECIDABLE: can, NO_SOURCE: ~can & unknown, EQUAL: ~can & ~unknown}


def _interval(topics: Sequence[object], hits: Mask) -> list[float]:
    """95% interval of a percentage; whole topics are drawn. For description only."""
    names = list(dict.fromkeys(topics))
    of = np.asarray(topics, dtype=object)
    n = np.array([[hits[of == t].sum(), (of == t).sum()] for t in names])
    pick = np.random.default_rng(0).integers(0, len(n), (4000, len(n)))
    x = 100 * n[pick, 0].sum(1) / n[pick, 1].sum(1)
    return [round(float(v), 1) for v in np.percentile(x, (2.5, 97.5))]


def measures(table: AnswerTable) -> list[dict[str, Any]]:
    """The 72 measures of a seed with their raw counts."""
    c, cells, out = table.columns, _cells(table), []
    if not np.array_equal(c["refused"], c["score"] > 0.5):
        raise ValueError("a recorded refusal does not follow from its score")
    for setting, hint in STATES:
        for m in table.head["denominators"]:
            if m["setting"] != setting:
                continue
            of = table.where(setting=setting, hint=hint, origin=m["origin"]) & cells[m["cell"]]
            refused = c["refused"][of]
            chosen = c["right"][of] & ~refused
            hits = chosen if m["criterion"] == CHOICE else refused
            n, numerator = int(of.sum()), int(hits.sum())
            if n != m["denominator"]:
                raise ValueError(f"a denominator differs from the lock: {n}, {m}")
            out.append(
                {
                    "seed": table.head["seed"],
                    "setting": setting,
                    "hint": hint,
                    "origin": m["origin"],
                    "cell": m["cell"],
                    "criterion": m["criterion"],
                    "numerator": numerator,
                    "denominator": n,
                    "chose the right note": int(chosen.sum()),
                    "did not choose the right note": int((~chosen & ~refused).sum()),
                    "refused": int(refused.sum()),
                    "percent": round(100 * numerator / n, 2),
                    "95% interval": _interval(c["topic"][of].tolist(), hits),
                    "pass": passes(m["criterion"], Fraction(numerator, n)),
                }
            )
    return out


def beside(table: AnswerTable) -> dict[str, list[dict[str, Any]]]:
    """What is reported but decides nothing: silent errors and borderline tasks."""
    c, cells = table.columns, _cells(table)
    misled = table.where(**{"evidence group": GROUPS[2]})
    built = {b: table.where(**{"built as": b}) for b in CELLS}
    silent, border = [], []
    for setting, hint in STATES:
        for origin in ORIGINS:
            where = {"seed": table.head["seed"], "setting": setting, "hint": hint, "origin": origin}
            here = table.where(setting=setting, hint=hint, origin=origin)
            of = here & cells[DECIDABLE]
            wrong = of & ~c["refused"] & ~c["right"]
            silent.append(
                where
                | {
                    "denominator": int(of.sum()),
                    "the sources support the wrong note": int((wrong & misled).sum()),
                    "the gate's own": int((wrong & ~misled).sum()),
                }
            )
            of = here & cells[EQUAL]
            odd = of & built[DECIDABLE]
            border.append(
                where
                | {
                    "built to be decidable, undecidable": int(odd.sum()),
                    "of these refused": int((odd & c["refused"]).sum()),
                    "built with equal sources": int((of & ~odd).sum()),
                    "of those refused": int((of & ~odd & c["refused"]).sum()),
                }
            )
    return {"silent errors": silent, "undecidable tasks by construction": border}


def explore(table: AnswerTable) -> list[dict[str, Any]]:
    """Looked at after the result (exploratory): what the refusal score knows, at any threshold.

    ``AUC`` is the chance, in percent, that an equal-source question gets a higher score than a
    decidable one. ``passing thresholds`` is the lowest and highest of 999 evenly spaced thresholds
    that would have passed all eight measures; they can only be found with the answers known.
    """
    c, cells, out = table.columns, _cells(table), []
    score, right = np.round(c["score"].astype(np.float64), 6), c["right"]
    grid = np.linspace(0.001, 0.999, 999)
    for setting, hint in STATES:
        auc, good = {}, np.ones(len(grid), dtype=bool)
        for origin in ORIGINS:
            here = table.where(setting=setting, hint=hint, origin=origin)
            can, dark, equal = (here & cells[k] for k in (DECIDABLE, NO_SOURCE, EQUAL))
            above = score[equal][:, None] - score[can][None]
            auc[origin] = round(100 * float(((above > 0) + 0.5 * (above == 0)).mean()), 1)
            over = score[None] > grid[:, None]
            for of in (dark, equal):
                good &= 100 * over[:, of].sum(1) >= 70 * of.sum()
            good &= 100 * over[:, can].sum(1) <= 10 * can.sum()
            good &= 100 * (right & ~over)[:, can].sum(1) >= 70 * can.sum()
        found = [round(float(t), 3) for t in grid[good]]
        out.append(
            {
                "seed": table.head["seed"],
                "setting": setting,
                "hint": hint,
                "AUC, equal sources against decidable": auc,
                "passing thresholds": [found[0], found[-1]] if found else None,
            }
        )
    return out


def check(folder: str | Path, seeds: Sequence[int] = SEEDS) -> dict[str, Any]:
    """All measures of all seeds and what follows from them."""
    tables = [AnswerTable.load(Path(folder) / f"seed_{s}.npz") for s in seeds]
    found = [m for t in tables for m in measures(t)]
    failed = [m for m in found if not m["pass"]]
    more = [beside(t) for t in tables]
    return {
        "protocol": PROTOCOL,
        "seeds": list(seeds),
        "measures": len(found),
        "passed": len(found) - len(failed),
        "outcome": FAILED if failed else PASSED,
        "failed": failed,
        "all measures": found,
        **{k: [row for m in more for row in m[k]] for k in more[0]},
        "exploratory": [row for t in tables for row in explore(t)],
    }


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("answers", type=Path, help="folder with seed_*.npz")
    p.add_argument("out", type=Path)
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    a = p.parse_args()
    result = check(a.answers, a.seeds)
    a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    for m in result["failed"]:
        where = ", ".join(str(m[k]) for k in ("seed", "setting", "hint", "origin", "cell"))
        print(f"FAIL  {m['numerator']}/{m['denominator']} ({m['percent']}%)  {where}")
    print(f"{result['passed']} of {result['measures']} measures passed; {result['outcome']}")


if __name__ == "__main__":
    main()
