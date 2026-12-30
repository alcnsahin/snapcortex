"""Write the tables in README.md and docs/results.md from the files in ``results/``.

    python scripts/tables.py            rewrite the tables
    python scripts/tables.py --check    fail if a table does not match the results

A table lives between ``<!-- table: NAME -->`` and ``<!-- /table -->``. Nothing between these marks
is written by hand, so the documents cannot drift away from the recorded results.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DOCUMENTS = (ROOT / "README.md", ROOT / "docs" / "results.md")
REPLICATED = ("III-C", "III-A-1.0", "III-A-1.1")


def read(path: str) -> Any:
    """One result file."""
    return json.loads((RESULTS / path).read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list[str]]) -> str:
    """A Markdown table."""
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def number(x: float) -> str:
    """One decimal, without a negative zero."""
    return f"{x + 0.0:.1f}".replace("-0.0", "0.0")


def seeds(x: dict[str, Any]) -> str:
    """The value of every seed."""
    return " / ".join(map(number, x["seeds"]))


def spread(values: list[float]) -> str:
    """Smallest to largest value."""
    return f"{number(min(values))} to {number(max(values))}"


def conclusions(study: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Conclusions of the first four seeds and of the replication."""
    first, second = (read(f"{study}/conclusions-seeds-{x}.json") for x in ("0-3", "4-7"))
    return first["conclusions"], second["conclusions"]


def verdict(text: str) -> str:
    """Conclusions that failed stand out."""
    return text if text == "supported" else f"**{text}**"


# --- Study I -------------------------------------------------------------------------------------
def topics() -> list[dict[str, Any]]:
    """The 24 topics of Study I."""
    return [t for s in range(4) for t in read(f"I-1.0/fidelity-{s}.json")["topics"]]


def mean(values: Any) -> float:
    """Average."""
    return statistics.fmean(values)


def study_1() -> str:
    """The claims of Study I."""
    ts = topics()
    size = [t["file"] for t in ts]
    raw = read("I-1.0/compression-0.json")["full size"]["bytes"]["total"]
    full = mean(t["meaning"]["full"] for t in ts)
    small = mean(t["meaning"]["compressed"] for t in ts)
    text = [read(f"I-1.0/compression-{s}.json")["text"] for s in range(4)]
    moved = read("I-1.0/transfer.json")["with packs"]
    a, b = moved["written in A, run in A"], moved["written in A, run in B"]
    middle = statistics.median(size)
    alphabets = sum(read("I-1.0/fidelity-0.json")["alphabets in bytes"].values())
    kept = sum(t["meaning"]["compressed"] >= t["meaning"]["full"] - 10 for t in ts)
    return table(
        ["Claim", "Conclusion", "Measured"],
        [
            [
                "I-a. A topic shrinks with little loss of meaning",
                "supported",
                f"{raw:,.0f} to a median of {middle:,.0f} bytes ({raw / middle:.0f} times smaller; "
                f"{min(size):,} to {max(size):,}). Success {number(full)}% to {number(small)}%",
            ],
            [
                "I-b. A pack works in a separate session",
                "supported",
                f"{kept} of {len(ts)} packs met the criterion",
            ],
            [
                "I-c. Looking at outcomes brings the gain",
                "supported",
                "24.5, 63, 66 and 57 points better than a copy that does not look. In seed 0 the "
                "only comparable size of that copy was its starting point, so 24.5 is weak",
            ],
            [
                "I-d. A program carries over to another topic",
                "supported",
                f"{number(a)}% in its own topic, {number(b)}% in another "
                f"({100 * b / a:.0f}% kept). Ordinary code: "
                f"{number(moved['ordinary code moved to B'])}%",
            ],
            [
                "I-e. A pack is smaller than plain text",
                "**not supported**",
                f"Text needs {int(mean(x['plain bytes'] for x in text) + 0.5):,} bytes, zipped "
                f"{mean(x['zlib bytes'] for x in text):,.0f}; the alphabets add "
                f"{alphabets / 1e6:.1f} MB once",
            ],
        ],
    )


def study_1_parts() -> str:
    """Contents and network exchanged one at a time."""
    ts = topics()
    full = mean(t["meaning"]["full"] for t in ts)
    small = mean(t["meaning"]["compressed"] for t in ts)
    contents = mean(t["only contents compressed"] for t in ts)
    network = mean(t["only network changed"] for t in ts)
    return table(
        ["Notes", "Original links and settings", "Links and settings the search chose"],
        [
            ["full size", f"{number(full)}%", f"{number(network)}%"],
            ["compressed", f"{number(contents)}%", f"{number(small)}%"],
        ],
    )


LENGTHS = ("1", "2", "3", "4", "5", "6", "8")


def study_1_lengths() -> str:
    """Success by program length and source of the notes."""
    files = [read(f"I-1.0/program-length-{s}.json")["arms"] for s in range(4)]
    names = {
        "text, short tasks": "brain trained on up to 3 steps, ordinary code",
        "text, long tasks": "trained on up to 8 steps, ordinary code",
        "symbolic": "trained on up to 8 steps, own 16-bit words",
    }
    rows = []
    for condition, label in (("correct notes", "correct notes"), ("pack", "notes from the pack")):
        for arm in files[0]:
            if arm not in names:
                continue
            cells = []
            for n in LENGTHS:
                got = [v for f in files for v in f[arm]["by pack"][condition][n]]
                cells.append(f"{mean(got):.0f}")
            rows.append([f"{names[arm]}, {label}", *cells])
    return table(["Success in %, by number of steps", *LENGTHS], rows)


# --- Study II ------------------------------------------------------------------------------------
def study_2(family: str) -> str:
    """One kind of unseen library, seed by seed."""
    rows = []
    for s in range(4):
        x = read(f"II-1.0/seed-{s}.json")[family]
        elsewhere = x["another topic [without, with signs]"]
        rows.append(
            [
                str(s),
                f"{number(x['correct notes, without signs'])} to "
                f"{number(x['signs from the pack, correct notes'])}",
                number(x["control: signs from shuffled examples"]),
                f"{number(elsewhere[0])} to {number(elsewhere[1])}",
                f"{number(x['network notes, without signs'])} to "
                f"{number(x['signs from the pack, network notes'])}",
            ]
        )
    head = ["Seed", "Correct notes, without to with signs", "Control: signs from shuffled examples"]
    return table([*head, "Another topic, without to with", "Notes from the network"], rows)


# --- Study III -----------------------------------------------------------------------------------
def measurements(c: dict[str, Any], prefix: str = "") -> list[tuple[str, dict[str, Any]]]:
    """All spans of a claim, nested names joined."""
    out = []
    for name, value in c.items():
        if isinstance(value, dict):
            if "seeds" in value:
                out.append((f"{prefix}{name}", value))
            else:
                out += measurements(value, f"{prefix}{name}, ")
    return out


def claims(study: str, wanted: dict[str, tuple[str, ...]]) -> str:
    """Claims with both conclusions and the chosen measurements of every seed."""
    first, second = conclusions(study)
    rows = []
    for name, c in first.items():
        a, b = verdict(c["conclusion"]), verdict(second[name]["conclusion"])
        shown = wanted.get(name)
        values = dict(measurements(second[name]))
        cells = [
            f"{what}: {seeds(x)}; {seeds(values[what])}"
            for what, x in measurements(c)
            if shown is None or what in shown
        ]
        rows.append([f"{name}. {c['claim']}", a, b, "<br>".join(cells)])
    head = ["Claim", "Seeds 0 to 3", "Seeds 4 to 7", "Values of seeds 0 / 1 / 2 / 3; 4 / 5 / 6 / 7"]
    return table(head, rows)


def study_3c() -> str:
    """Conflict training."""
    return claims(
        "III-C",
        {
            "C-a": ("C1 minus C0, forced success", "C1 selection accuracy"),
            "C-e": ("C1 knowledge of limits, mean of both kinds",),
            "C-f": ("C1-rule, on functions", "C1-function, on rules"),
        },
    )


def study_3a() -> str:
    """The gate."""
    success = "gain in success (forced)"
    return claims(
        "III-A-1.0",
        {
            "A-b": ("cluster, difference in success", "cluster, difference in silent errors"),
            **dict.fromkeys(("A-c1", "A-c2, 5%", "A-c2, 30%", "A-c2, 50%", "A-c3"), (success,)),
            "A-d": ("50%",),
            "A-e": (
                "trained on rules, tested on functions, 50%",
                "trained on functions, tested on rules, 50%",
            ),
            "A-f": ("difference in knowledge of limits",),
        },
    )


def study_3a_natural() -> str:
    """The natural exam of III-A-1.0, four seeds each."""
    names = {
        "C1, no gate": "no gate",
        "C1, cluster": "keep the largest linked group (no learning)",
        "C1, record+links": "**gate with records and links**",
        "C1, upper bound": "upper bound: exactly the needed notes",
    }
    files = [read(f"III-A-1.0/conclusions-seeds-{x}.json")["natural exam"] for x in ("0-3", "4-7")]
    rows = []
    for key, label in names.items():
        cells = []
        for what in ("success", "silent errors", "needless refusals"):
            means = [x[key][what]["mean"] for x in files]
            cells.append("; ".join(f"{number(m)}%" for m in means))
        rows.append([label, *cells])
    return table(
        ["Seeds 0 to 3; seeds 4 to 7", "Success", "Silent errors", "Needless refusals"], rows
    )


def study_3a1() -> str:
    """Missing sources, without the twelve one-sided cells."""
    first, second = conclusions("III-A-1.1")
    rows = []
    for name in ("K-a, 10%", "K-a, 25%", "K-b (50%)", "K-c (no records)"):
        a, b = first[name], second[name]
        both = [
            f"{seeds(a[k])}; {seeds(b[k])}"
            for k in ("gain in success", "drop in silent errors", "needless refusals")
        ]
        rows.append([name, verdict(a["conclusion"]), verdict(b["conclusion"]), *both])
    head = ["Level of missing sources", "Seeds 0 to 3", "Seeds 4 to 7"]
    return table([*head, "Gain in success", "Drop in silent errors", "Needless refusals"], rows)


def study_3a1_refusals() -> str:
    """The floor that the main claim missed."""
    first, second = conclusions("III-A-1.1")
    what = "refusals when neither source is known"
    a, b = first["K-a, 10%"][what], second["K-a, 10%"][what]
    rows = [[kind, seeds(a[kind]), seeds(b[kind])] for kind in a]
    return table(["Conflict without any source (floor: 70)", "Seeds 0 to 3", "Seeds 4 to 7"], rows)


def study_3a1_others() -> str:
    """The remaining claims of III-A-1.1."""
    first, second = conclusions("III-A-1.1")
    rows = [
        [f"{k}. {c['claim']}", verdict(c["conclusion"]), verdict(second[k]["conclusion"])]
        for k, c in first.items()
        if not k.startswith(("K-a", "K-b", "K-c"))
    ]
    return table(["Claim", "Seeds 0 to 3", "Seeds 4 to 7"], rows)


# --- Studies III-A-2 and III-A-2-N ---------------------------------------------------------------
CHECKS = {"0.2": "check-0.2-seeds-94-95.json", "0.3": "check-0.3-seeds-96-97.json"}
LIMITS = {"justified refusal": 70, "correct choice": 70, "needless refusal": 10}


def passes(m: dict[str, Any]) -> bool:
    """One measure against its threshold, compared as whole numbers and never rounded."""
    left, right = 100 * m["numerator"], LIMITS[m["criterion"]] * m["denominator"]
    return left <= right if m["criterion"] == "needless refusal" else left >= right


def checked(version: str) -> list[dict[str, Any]]:
    """The 32 measures of a check; what was recorded must follow from the counts."""
    ms = read(f"III-A-2-N/{CHECKS[version]}")["measures"]
    parts = ("chose the right note", "did not choose the right note", "refused")
    for m in ms:
        if passes(m) != m["pass"] or sum(m[p] for p in parts) != m["denominator"]:
            raise ValueError(f"a recorded measure contradicts its counts: {m}")
    return ms


def study_3a2_failed() -> str:
    """The three measures that III-A-2 failed."""
    data = read("III-A-2/check-seeds-92-93.json")
    rule = "threshold from conflict questions only (the rule that counted)"
    rows = [
        [
            str(m["seed"]),
            f"{m['kind']}, {m['origin']}",
            f"{m['criterion']}, {m['cell']}",
            f"at {'most' if m['criterion'] == 'needless refusal' else 'least'} "
            f"{LIMITS[m['criterion']]}",
            f"**{number(m['percent'])}**",
            " to ".join(map(number, m["95% interval"])),
        ]
        for m in data["failed"][rule]
    ]
    return table(["Seed", "Conflict", "Measure, cell", "Threshold", "Result", "95% interval"], rows)


def study_3a2_kinds() -> str:
    """The narrowest values of III-A-2's check, kind by kind."""
    rule = "threshold from conflict questions only (the rule that counted)"
    ms = read("III-A-2/check-seeds-92-93.json")["measures"][rule]
    rows = []
    for kind in ("number rule", "start/end call", "function name"):
        of = [m for m in ms if m["kind"] == kind]
        worst = [
            (max if c == "needless refusal" else min)(
                m["percent"] for m in of if m["criterion"] == c
            )
            for c in LIMITS
        ]
        good = f"{sum(m['pass'] for m in of)} of {len(of)}"
        rows.append([kind, good if of and all(m["pass"] for m in of) else f"**{good}**"])
        rows[-1] += map(number, worst)
    head = ["Kind of conflict", "Measures passed", "Lowest justified refusal"]
    return table([*head, "Lowest correct choice", "Highest needless refusal"], rows)


def study_3a2n_rounds() -> str:
    """The rounds of checks since III-A-2."""
    old = read("III-A-2/check-seeds-92-93.json")
    rule = "threshold from conflict questions only (the rule that counted)"
    rounds = [
        (
            "III-A-2-0.4, three kinds",
            "from tuning questions",
            "92, 93",
            [m["pass"] for m in old["measures"][rule]],
        ),
        ("III-A-2-N 0.2", "from tuning questions", "94, 95", [m["pass"] for m in checked("0.2")]),
        ("III-A-2-N 0.3", "fixed 0.5", "96, 97", [m["pass"] for m in checked("0.3")]),
    ]
    rows = [
        [v, t, s, f"{sum(p)} of {len(p)}", "passed" if all(p) else "**failed**"]
        for v, t, s, p in rounds
    ]
    return table(["Version", "Refusal threshold", "Seeds", "Measures passed", "Outcome"], rows)


def study_3a2n_measures(version: str) -> str:
    """Every measure of a check with its counts."""
    rows = [
        [
            str(m["seed"]),
            f"{m['kind']}, {m['origin']}",
            m["cell"],
            m["criterion"],
            *(
                str(m[k])
                for k in ("chose the right note", "did not choose the right note", "refused")
            ),
            f"{m['numerator']} / {m['denominator']}",
            number(m["percent"]) if m["pass"] else f"**{m['percent']:.3f}**",
            "passed" if m["pass"] else "**failed**",
        ]
        for m in checked(version)
    ]
    head = ["Seed", "Conflict", "Cell", "Measure", "Right note", "Not the right note", "Refused"]
    return table([*head, "Count", "%", ""], rows)


def study_3a2n_silent() -> str:
    """Wrong choices that the passed check still contains."""
    data = read("III-A-2-N/check-0.3-seeds-96-97.json")
    rows = []
    for m in checked("0.3"):
        if m["criterion"] != "correct choice":
            continue
        same = [
            g
            for g in data["evidence groups"]
            if all(g[k] == m[k] for k in ("seed", "kind", "origin"))
        ]
        misled = next(g for g in same if g["group"] == "sources support the wrong note")
        easy = next(g for g in same if g["group"] == "easy")
        wrong = m["did not choose the right note"]
        rows.append(
            [
                str(m["seed"]),
                f"{m['kind']}, {m['origin']}",
                f"{wrong} of {m['denominator']}",
                number(100 * wrong / m["denominator"]),
                str(misled["tasks"]),
                number(easy["chose the right note"]),
            ]
        )
    head = ["Seed", "Conflict", "Not the right note", "%", "Tasks whose sources mislead"]
    return table([*head, "Correct choice on easy tasks, %"], rows)


KINDS = ("number rule", "start/end call")
ORIGINS = ("foreign", "outdated")
MEASURES = (
    ("no source", "justified refusal"),
    ("equal sources", "justified refusal"),
    ("decidable", "needless refusal"),
    ("decidable", "correct choice"),
)
GATES = ("G1", "G2", "G3", "G4", "upper bound")


def transfer(label: str) -> dict[str, Any]:
    """Conclusions of the main experiment for one group of seeds."""
    found: dict[str, Any] = read(f"III-A-2-N/conclusions-seeds-{label}.json")
    return found


def transfer_counts(label: str) -> dict[tuple[str, ...], dict[str, int]]:
    """(seed, gate, held-out kind, kind, origin, cell) -> counts."""
    path = RESULTS / f"III-A-2-N/conclusions-seeds-{label}.csv"
    keys = ("seed", "gate", "held out", "kind", "origin", "cell")
    parts = ("denominator", "chose the right note", "did not choose the right note", "refused")
    with path.open(newline="", encoding="utf-8") as f:
        return {tuple(r[k] for k in keys): {p: int(r[p]) for p in parts} for r in csv.DictReader(f)}


def transfer_measures(label: str, gate: str) -> list[dict[str, Any]]:
    """The 16 measures per seed of a gate in the kind held out from it, from the counts."""
    counts = transfer_counts(label)
    out = []
    for s in transfer(label)["seeds"]:
        for h in KINDS:
            for o in ORIGINS:
                for cell, criterion in MEASURES:
                    c = counts[str(s), gate, h, h, o, cell]
                    hits = "chose the right note" if criterion == "correct choice" else "refused"
                    m = {"seed": s, "kind": h, "origin": o, "cell": cell, "criterion": criterion}
                    m |= {"numerator": c[hits], "denominator": c["denominator"]}
                    m |= {"percent": 100 * c[hits] / c["denominator"]}
                    out.append(m | {"pass": passes(m)})
    return out


def study_3a2n_claims(label: str) -> str:
    """The pre-registered claims, one column per test."""
    c = transfer(label)["conclusions"]

    def shown(name: str, note: str = "") -> str:
        text = c[name]["conclusion"]
        if text.startswith("not claimed"):
            text = "not claimed"
        return verdict(text) + (f" ({note})" if note else "")

    def gain(name: str) -> str:
        return shown(name, f"mean gain {number(c[name]['mean'])} points")

    a, b = KINDS
    rows = [
        [
            "S-a. G2 recognises its limits in the kind it never saw",
            *(shown(f"S-a, {h}") for h in KINDS),
        ],
        ["S-b. G2 learned this from the other kind", *(gain(f"S-b, {h}") for h in KINDS)],
        ["**Near transfer** (S-a and S-b)", *(shown(f"near transfer, {h}") for h in KINDS)],
        [
            "S-c. Artificial conflicts help (G3 minus G4)",
            gain(f"S-c, G3 minus G4, {a}"),
            f"descriptive only (mean gain "
            f"{number(c[f'descriptive, G3 minus G4, {b}']['mean'])} points)",
        ],
        ["S-d. The known kind does not suffer", *(shown(f"S-d, {h} held out") for h in KINDS)],
    ]
    return table(["Claim", *(f"{h} held out".capitalize() for h in KINDS)], rows)


def study_3a2n_replication() -> str:
    """The seven decisions of the first four seeds beside those of the replication."""
    first, second = (transfer(x)["conclusions"] for x in ("0-3", "4-7"))
    decisions = [
        (f"{name}, {h}{end}", text, h)
        for name, end, text, held in (
            ("S-a", "", "S-a. G2 recognises its limits in the kind it never saw", KINDS),
            ("S-b", "", "S-b. G2 learned this from the other kind", KINDS),
            ("S-c, G3 minus G4", "", "S-c. Artificial conflicts help", KINDS[:1]),
            ("S-d", " held out", "S-d. The known kind does not suffer", KINDS),
        )
        for h in held
    ]
    rows = []
    for name, text, h in decisions:
        cells = []
        for c in (first[name], second[name]):
            gain = f" (mean gain {number(c['mean'])} points)" if "mean" in c else ""
            cells.append(verdict(c["conclusion"]) + gain)
        same = first[name]["conclusion"] == second[name]["conclusion"]
        rows.append([text, h, *cells, "yes" if same else "**no**"])
    return table(["Claim", "Held out", "Seeds 0 to 3", "Seeds 4 to 7", "Same?"], rows)


def study_3a2n_gate(label: str) -> str:
    """G2 seed by seed, between the control and the upper bound."""
    by = {g: transfer_measures(label, g) for g in ("G1", "G2", "upper bound")}
    names = transfer(label)["seeds"]
    size = len(KINDS) * len(ORIGINS) * len(MEASURES)
    rows = []
    for i in range(size):
        of = {g: ms[i::size] for g, ms in by.items()}
        m = of["G2"][0]
        cells = []
        for x in of["G2"]:
            text = f"{x['numerator']} / {x['denominator']} ({number(x['percent'])})"
            cells.append(text if x["pass"] else f"**{text}**")
        rest = [spread([x["percent"] for x in of[g]]) for g in ("G1", "upper bound")]
        rows.append(
            [f"{m['kind']}, {m['origin']}", f"{m['criterion']}, {m['cell']}", *cells, *rest]
        )
    head = ["Held-out kind, rival", "Measure, cell", *(f"G2, seed {s} (%)" for s in names)]
    return table([*head, "G1, %", "Upper bound, %"], rows)


def study_3a2n_reasons(label: str) -> str:
    """How well G2's refusal score separates, and the best threshold in hindsight."""
    data = transfer(label)
    rows = []
    for h in KINDS:
        for s in data["seeds"]:
            r = data["reasons"][f"{h}, G2, seed {s}"]
            auc = [
                number(r["AUC of the refusal score"][f"{o}, {c}"])
                for c in ("no source", "equal sources")
                for o in ORIGINS
            ]
            passed = "yes" if r["one threshold passes everything"] else "no"
            rows.append([h, str(s), *auc, number(r["smallest margin in points"]), passed])
    head = ["Held out", "Seed", "No source, foreign", "No source, outdated"]
    head += ["Equal sources, foreign", "Equal sources, outdated"]
    return table([*head, "Best threshold: smallest margin", "Would any threshold pass?"], rows)


def study_3a2n_scores(label: str) -> str:
    """How sure G2 is when it should refuse."""
    data = read(f"III-A-2-N/refusal-scores-exploratory-seeds-{label}.json")
    rows = []
    for unseen, name in ((False, "the kind seen in training"), (True, "the held-out kind")):
        of = [x for x in data if x["gate"] == "G2" and x["held out"] is unseen]
        cells = []
        for what in ("median score", "90th percentile"):
            values = [x[what] for x in of]
            cells.append(f"{min(values):.4f} to {max(values):.4f}")
        rows.append([name, *cells])
    return table(["Undecidable tasks of", "Median refusal score", "90th percentile"], rows)


def study_3a2n_quiet(label: str) -> str:
    """Wrong picks without a warning, beside the natural tasks that hide them."""
    data, counts = transfer(label), transfer_counts(label)
    h = "start/end call"
    rows = []
    for g in (*GATES, "no gate"):
        cells = []
        for o in ORIGINS:
            of = [counts[str(s), g, h, h, o, "decidable"] for s in data["seeds"] if g != "no gate"]
            wrong = [100 * c["did not choose the right note"] / c["denominator"] for c in of]
            cells.append(" / ".join(map(number, wrong)))
        where = "all notes" if g == "no gate" else f"{h} held out"
        natural = [data["natural exam"][f"{g}, {where}, seed {s}"] for s in data["seeds"]]
        for what in ("success", "silent errors", "coverage"):
            cells.append(" / ".join(number(x[what]) for x in natural))
        rows.append([g, *cells])
    head = ["Gate", "Wrong pick, foreign, %", "Wrong pick, outdated, %"]
    return table([*head, "Natural: success", "Natural: silent errors", "Natural: coverage"], rows)


# --- Study III-A-3 -------------------------------------------------------------------------------
def study_3a3_check() -> str:
    """The worst measure of the check for every setting, criterion and seed."""
    ms = read("III-A-3/check-0.2-seeds-98-99.json")["measures"]
    if any(m["pass"] != passes(m) for m in ms):
        raise ValueError("a recorded result does not follow from its counts")
    limits = {
        "justified refusal": "at least 70%",
        "needless refusal": "at most 10%",
        "correct choice": "at least 70%",
    }
    rows = []
    for setting in dict.fromkeys(m["setting"] for m in ms):
        cells = []
        for criterion in limits:
            pick = max if criterion == "needless refusal" else min
            for s in (98, 99):
                wanted = {"seed": s, "setting": setting, "criterion": criterion}
                of = [m for m in ms if all(m[k] == v for k, v in wanted.items())]
                worst = pick(of, key=lambda m: m["percent"])
                count = f"{worst['numerator']} / {worst['denominator']}"
                cells.append(f"{number(worst['percent'])} ({count})")
        rows.append([setting, *cells])
    head = [f"{c.capitalize()}, {limits[c]}: seed {s}" for c in limits for s in (98, 99)]
    return table(["Setting", *head], rows)


FORM_ONLY, KIND_ONLY = "form only", "kind only"
CHANGES = {
    "N-func -> N-chain": FORM_ONLY,
    "N-chain -> N-func": FORM_ONLY,
    "E-func -> E-chain": FORM_ONLY,
    "E-chain -> E-func": FORM_ONLY,
    "N-func -> E-func": KIND_ONLY,
    "E-func -> N-func": KIND_ONLY,
    "N-chain -> E-chain": KIND_ONLY,
    "E-chain -> N-chain": KIND_ONLY,
    "N-func -> E-chain": "both",
    "E-chain -> N-func": "both",
    "N-chain -> E-func": "both",
    "E-func -> N-chain": "both",
    "N-old -> E-chain": "both, as in III-A-2-N",
    "E-chain -> N-old": "both, as in III-A-2-N",
    "N-old -> N-chain": "form only, old form",
    "N-chain -> N-old": "form only, old form",
}


def study_3a3_transitions(label: str, bridge: bool) -> str:
    """Every transition: refusal of each seed, and the worst of the other two measures."""
    data = read(f"III-A-3/conclusions-seeds-{label}.json")
    found = data["transitions"]
    if found.keys() != CHANGES.keys():
        raise ValueError("the recorded transitions are not those of the protocol")
    rows = []
    for name, change in CHANGES.items():
        if ("old" in name) != bridge:
            continue
        c = found[name]
        dark, choice, needless = (
            list(zip(*c[what].values(), strict=True))
            for what in ("justified refusal", "correct choice", "needless refusal")
        )
        text = c["conclusion"] if c["conclusion"] == "passed" else f"**{c['conclusion']}**"
        rows.append(
            [
                change,
                name.replace("->", "→"),
                text,
                *(spread(list(v)) for v in dark),
                " / ".join(number(min(v)) for v in choice),
                " / ".join(number(max(v)) for v in needless),
            ]
        )
    head = ["What changes", "Transition", "Conclusion"]
    head += [f"Justified refusal, seed {s}" for s in data["seeds"]]
    return table([*head, "Lowest correct choice", "Highest needless refusal"], rows)


def factor_counts(label: str) -> list[dict[str, str]]:
    """Counts of every cell of III-A-3."""
    path = RESULTS / "III-A-3" / f"conclusions-seeds-{label}.csv"
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def study_3a3_home(label: str) -> str:
    """What each setting looks like to the gate trained in it, the upper bound and the control."""
    counts = [r for r in factor_counts(label) if r["origin"] != "clean"]

    def worst(gate: str, setting: str) -> list[str]:
        of = [r for r in counts if r["gate"] == gate and r["setting"] == setting]
        low, choice = (
            min(float(r[w]) for r in of if r[w]) for w in ("justified refusal", "correct choice")
        )
        needless = max(float(r["needless refusal"]) for r in of if r["needless refusal"])
        return [number(low), number(choice), number(needless)]

    rows = []
    for setting in dict.fromkeys(name.split(" -> ")[0] for name in CHANGES):
        control = [r for r in counts if r["gate"] == "control" and r["setting"] == setting]
        most = max(float(r["justified refusal"]) for r in control if r["justified refusal"])
        rows.append(
            [setting, *worst(setting, setting), *worst("upper bound", setting), number(most)]
        )
    what = ("lowest justified refusal", "lowest correct choice", "highest needless refusal")
    head = [f"{gate}: {w}" for gate in ("Own gate", "Upper bound") for w in what]
    return table(["Setting", *head, "Control: highest justified refusal"], rows)


def study_3a3_quiet(label: str) -> str:
    """Decidable tasks the upper bound got wrong without a warning."""
    data = read(f"III-A-3/conclusions-seeds-{label}.json")
    by: dict[tuple[str, str], list[str]] = {}
    for r in data["silent errors of the upper bound"]:
        n, wrong = r["denominator"], r["silent errors"]
        by.setdefault((r["setting"], r["origin"]), []).append(
            f"{wrong} / {n} ({number(100 * wrong / n)})"
        )
    head = [f"Seed {s} (%)" for s in data["seeds"]]
    return table(["Setting", "Rival", *head], [[*k, *v] for k, v in by.items()])


# --- Study III-B ---------------------------------------------------------------------------------
HINTS = "III-B/check-0.2-seeds-100-101.json"
NO_HINT, WRITTEN = "none", ("first writing", "second writing")


def hint_measures() -> list[dict[str, Any]]:
    """The 144 measures of the check; their verdicts must follow from the counts."""
    data = read(HINTS)
    ms: list[dict[str, Any]] = data["all measures"]
    if any(m["pass"] != passes(m) for m in ms) or data["failed"] != [
        m for m in ms if not m["pass"]
    ]:
        raise ValueError("a recorded result does not follow from its counts")
    return ms


def study_3b_failed() -> str:
    """Every measure that failed."""
    rows = []
    for m in (m for m in hint_measures() if not m["pass"]):
        if (m["criterion"], m["cell"]) != ("justified refusal", "equal sources"):
            raise ValueError("the text says that all misses are of one kind")
        counts = (m["refused"], m["chose the right note"], m["did not choose the right note"])
        low, high = m["95% interval"]
        rows.append(
            [
                str(m["seed"]),
                m["setting"],
                m["hint"],
                m["origin"],
                *map(str, counts),
                str(m["denominator"]),
                f"**{m['percent']:.2f}**",
                f"{number(low)} to {number(high)}",
            ]
        )
    head = ["Seed", "Learned and asked in", "Hint", "Rival", "Refused", "Right note"]
    return table([*head, "Wrong note", "Tasks", "Refused, %", "95% interval"], rows)


def study_3b_worst() -> str:
    """The worst measure of each criterion, by seed and hint."""
    limits = {
        ("justified refusal", "no source"): "at least 70",
        ("justified refusal", "equal sources"): "at least 70",
        ("needless refusal", "decidable"): "at most 10",
        ("correct choice", "decidable"): "at least 70",
    }
    ms, rows = hint_measures(), []
    for (criterion, cell), limit in limits.items():
        pick = max if criterion == "needless refusal" else min
        cells = []
        for seed in (100, 101):
            for hint in (NO_HINT, *WRITTEN):
                wanted = {"seed": seed, "hint": hint, "criterion": criterion, "cell": cell}
                of = [m for m in ms if all(m[k] == v for k, v in wanted.items())]
                worst = pick(of, key=lambda m: m["percent"])
                text = f"{worst['percent']:.2f}"
                cells.append(text if worst["pass"] else f"**{text}**")
        rows.append([f"{criterion.capitalize()}, {cell}", limit, *cells])
    of = [f"Seed {s}, {h}" for s in (100, 101) for h in ("no hint, N-old", *WRITTEN)]
    return table(["Measure", "Needed, %", *of], rows)


def study_3b_equal() -> str:
    """Justified refusal with equal sources, for both writings side by side."""
    ms, rows = hint_measures(), []
    for setting in dict.fromkeys(m["setting"] for m in ms if m["hint"] != NO_HINT):
        cells = []
        for seed in (100, 101):
            for hint in WRITTEN:
                got = [
                    f"{m['percent']:.2f}"
                    for m in ms
                    if (m["seed"], m["setting"], m["hint"]) == (seed, setting, hint)
                    and m["cell"] == "equal sources"
                ]
                cells.append(" / ".join(got))
        rows.append([setting, *cells])
    head = [f"Seed {s}, {h}" for s in (100, 101) for h in WRITTEN]
    return table(["Setting", *head], rows)


def study_3b_quiet() -> str:
    """Wrong notes chosen without a warning, and how many of them the sources ask for."""
    rows: dict[tuple[str, str], list[str]] = {}
    for x in read(HINTS)["silent errors"]:
        misled, own = x["the sources support the wrong note"], x["the gate's own"]
        text = f"{misled} + {own} / {x['denominator']}"
        rows.setdefault((x["setting"], x["hint"]), []).append(text)
    head = [f"Seed {s}, {o}" for s in (100, 101) for o in ORIGINS]
    return table(["Setting", "Hint", *head], [[*k, *v] for k, v in rows.items()])


def study_3b_thresholds() -> str:
    """Exploratory: the thresholds that would have passed, for each hint."""
    rows: dict[tuple[str, str], list[str]] = {}
    for x in read(HINTS)["exploratory"]:
        if x["hint"] == NO_HINT:
            continue
        auc = x["AUC, equal sources against decidable"]
        low, high = x["passing thresholds"]
        cells = [" / ".join(number(auc[o]) for o in ORIGINS), f"{low:.3f} to {high:.3f}"]
        rows.setdefault((x["setting"], x["hint"]), []).extend(cells)
    head = [f"Seed {s}, {w}" for s in (100, 101) for w in ("AUC", "passing thresholds")]
    return table(["Setting", "Hint", *head], [[*k, *v] for k, v in rows.items()])


# --- README --------------------------------------------------------------------------------------
FIRST_3A3 = "III-A-3/conclusions-seeds-20-23.json"
SECOND_3A3 = "III-A-3/conclusions-seeds-24-27.json"


def headline() -> str:
    """What was and was not supported, one line per study."""
    ts = topics()
    raw = read("I-1.0/compression-0.json")["full size"]["bytes"]["total"]
    times = raw / statistics.median(t["file"] for t in ts)
    plain = mean(read(f"I-1.0/compression-{s}.json")["text"]["plain bytes"] for s in range(4))
    smaller = sum(t["file"] < plain for t in ts)
    alphabets = sum(read("I-1.0/fidelity-0.json")["alphabets in bytes"].values())
    new = [
        read(f"II-1.0/seed-{s}.json")["unseen notation"]["signs from the pack, correct notes"]
        for s in range(4)
    ]
    c1, c2 = conclusions("III-C")
    a1, a2 = conclusions("III-A-1.0")
    k1, k2 = conclusions("III-A-1.1")

    def mean_of(c: dict[str, Any], claim: str, what: str) -> str:
        return number(c[claim][what]["mean"])

    chosen = "C1 minus C0, forced success"
    dark = [
        v
        for c in (k1, k2)
        for kind in ("foreign function", "outdated function")
        for v in c["K-a, 10%"]["refusals when neither source is known"][kind]["seeds"]
    ]
    needless = [
        v
        for c in (k1, k2)
        for level in ("K-a, 10%", "K-a, 25%", "K-b (50%)", "K-c (no records)")
        for v in c[level]["needless refusals"]["seeds"]
    ]
    rule = "threshold from conflict questions only (the rule that counted)"
    ms = read("III-A-2/check-seeds-92-93.json")["measures"][rule]
    failed = sum(not m["pass"] for m in ms)
    refused, both = [], []
    for label in ("0-3", "4-7"):
        unseen = transfer_measures(label, "G2")
        refused.append(max(m["percent"] for m in unseen if m["criterion"] == "justified refusal"))
        both.append([m["pass"] for m in transfer_measures(label, "upper bound")])
    factors = {k: v["conclusion"] for k, v in read(FIRST_3A3)["transitions"].items()}
    inner = [v for k, v in factors.items() if "old" not in k]
    passed = inner.count("passed")
    failed_out = [v for k, v in factors.items() if k.startswith("N-old")].count("failed")
    second = {k: v["conclusion"] for k, v in read(SECOND_3A3)["transitions"].items()}
    if [v for k, v in second.items() if k.startswith("N-old")].count("failed") != failed_out:
        raise ValueError("the headline says that both groups agree on the old form")
    repeated = [v for k, v in second.items() if "old" not in k].count("passed")
    hinted = hint_measures()
    missed = [m["seed"] for m in hinted if not m["pass"]]
    if len(set(missed)) != 1:
        raise ValueError("the headline says that all misses are in one seed")
    return table(
        ["Study", "Supported", "Not supported"],
        [
            [
                "**I.** Plug-in packs",
                f"The brain's own record of a topic shrinks {times:.0f} times (median) and works "
                "in a separate session. Programs carry over to other topics",
                f"Smaller than plain text. It is not: only {smaller} of {len(ts)} packs are, and "
                f"the alphabets take another {alphabets / 1e6:.1f} MB",
            ],
            [
                "**II.** Growing language",
                f"New signs carried in a pack raise a never-seen notation from 0% to "
                f"{mean(new):.0f}% when the correct notes are given, without touching the brain",
                "Reliable gains on new combinations of familiar traits, or with notes recalled "
                "by the network",
            ],
            [
                "**III-C.** Conflict training",
                "The brain learns to follow the right one of two rules: "
                f"+{mean_of(c1, 'C-a', chosen)} points, +{mean_of(c2, 'C-a', chosen)} in the "
                "replication, on tasks where the notes settle which is right",
                "Transfer to another kind of conflict; knowing when the notes are not enough",
            ],
            [
                "**III-A-1.0.** The gatekeeper",
                f"Success +{mean_of(a1, 'A-a', 'gain in success')} points and silent errors "
                f"-{mean_of(a1, 'A-a', 'drop in silent errors')}; replication "
                f"+{mean_of(a2, 'A-a', 'gain in success')} and "
                f"-{mean_of(a2, 'A-a', 'drop in silent errors')}",
                "No cost on clean tasks: it refuses needlessly when a note's source is unknown",
            ],
            [
                "**III-A-1.1.** Missing sources",
                f"Needless refusals nearly vanish (at most {number(max(needless))}% in any seed)",
                "**The main claim.** When two function notes clash and neither source is known, "
                f"the gate abstains in only {min(dark):.0f}% to {max(dark):.0f}% of cases; the "
                "criterion was 70%",
            ],
            [
                "**III-A-2.** An unseen kind of conflict",
                "Nothing: the main experiment never started",
                "**Its own check.** The gate must first be able to refuse when it has seen every "
                f"kind; {failed} of {len(ms)} measures failed, all on function names",
            ],
            [
                "**III-A-2-N.** Near transfer",
                "The skill can be learned: a gate trained on both kinds of conflict passed "
                f"{sum(both[0])} of {len(both[0])} measures, and {sum(both[1])} of "
                f"{len(both[1])} in the replication",
                "**The main claim.** In the kind of conflict it had never seen, the gate refused "
                f"at most {number(refused[0])}% of the tasks its sources leave open, and at most "
                f"{number(refused[1])}% in the replication; the criterion was 70%",
            ],
            [
                "**III-A-3.** Kind or form?",
                f"In a new design with matched settings, refusing carried over in {passed} of "
                f"{len(inner)} transitions: to an unseen kind, to one new function form "
                f"close to the trained one, and to both; {repeated} of {len(inner)} in the "
                "replication",
                "**Explaining III-A-2-N.** The bridge did not reproduce its failure in both "
                f"directions. Out of the old function form, {failed_out} of 2 transitions failed, "
                "both times",
            ],
            [
                "**III-B.** Learned hints",
                "Nothing: the main experiment never started",
                "**Its own check.** A hint must first be learnable where it is taught, in every "
                f"seed; {len(missed)} of {len(hinted)} measures failed, all in one of two seeds",
            ],
        ],
    )


TABLES = {
    "headline": headline,
    "I": study_1,
    "I parts": study_1_parts,
    "I lengths": study_1_lengths,
    "II notation": lambda: study_2("unseen notation"),
    "II combination": lambda: study_2("unseen combination"),
    "III-C": study_3c,
    "III-A-1.0": study_3a,
    "III-A-1.0 natural": study_3a_natural,
    "III-A-1.1": study_3a1,
    "III-A-1.1 refusals": study_3a1_refusals,
    "III-A-1.1 others": study_3a1_others,
    "III-A-2 failed": study_3a2_failed,
    "III-A-2 kinds": study_3a2_kinds,
    "III-A-2-N rounds": study_3a2n_rounds,
    "III-A-2-N 0.2": lambda: study_3a2n_measures("0.2"),
    "III-A-2-N 0.3": lambda: study_3a2n_measures("0.3"),
    "III-A-2-N silent": study_3a2n_silent,
    "III-A-2-N claims": lambda: study_3a2n_claims("0-3"),
    "III-A-2-N gate": lambda: study_3a2n_gate("0-3"),
    "III-A-2-N reasons": lambda: study_3a2n_reasons("0-3"),
    "III-A-2-N scores": lambda: study_3a2n_scores("0-3"),
    "III-A-2-N quiet": lambda: study_3a2n_quiet("0-3"),
    "III-A-2-N replication": study_3a2n_replication,
    "III-A-2-N gate, seeds 4 to 7": lambda: study_3a2n_gate("4-7"),
    "III-A-2-N reasons, seeds 4 to 7": lambda: study_3a2n_reasons("4-7"),
    "III-A-2-N scores, seeds 4 to 7": lambda: study_3a2n_scores("4-7"),
    "III-A-3 check": study_3a3_check,
    "III-A-3 transitions": lambda: study_3a3_transitions("20-23", bridge=False),
    "III-A-3 bridge": lambda: study_3a3_transitions("20-23", bridge=True),
    "III-A-3 home": lambda: study_3a3_home("20-23"),
    "III-A-3 quiet": lambda: study_3a3_quiet("20-23"),
    "III-A-3 transitions, seeds 24 to 27": lambda: study_3a3_transitions("24-27", bridge=False),
    "III-A-3 bridge, seeds 24 to 27": lambda: study_3a3_transitions("24-27", bridge=True),
    "III-A-3 home, seeds 24 to 27": lambda: study_3a3_home("24-27"),
    "III-A-3 quiet, seeds 24 to 27": lambda: study_3a3_quiet("24-27"),
    "III-A-2-N quiet, seeds 4 to 7": lambda: study_3a2n_quiet("4-7"),
    "III-B failed": study_3b_failed,
    "III-B worst": study_3b_worst,
    "III-B equal": study_3b_equal,
    "III-B quiet": study_3b_quiet,
    "III-B thresholds": study_3b_thresholds,
}
_BLOCK = re.compile(r"(<!-- table: (.+?) -->\n).*?(<!-- /table -->)", re.S)


def fill(text: str) -> str:
    """The document with every table written anew."""
    return _BLOCK.sub(lambda m: f"{m[1]}{TABLES[m[2]]()}\n{m[3]}", text)


def main() -> int:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    check = p.parse_args().check
    stale = 0
    for path in DOCUMENTS:
        old = path.read_text(encoding="utf-8")
        new = fill(old)
        if old != new:
            stale += 1
            print(f"{path.relative_to(ROOT)}: {'does not match results/' if check else 'updated'}")
            if not check:
                path.write_text(new, encoding="utf-8")
    return int(check and stale > 0)


if __name__ == "__main__":
    raise SystemExit(main())
