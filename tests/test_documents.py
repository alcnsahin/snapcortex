"""Documents must match the results and point to things that exist."""

import csv
import gzip
import json
import re
import subprocess
import sys
from collections import Counter

import pytest

from conftest import ROOT
from snapcortex.studies.answers import AnswerTable

TRANSFER = ROOT / "results" / "III-A-2-N"
DOCUMENTS = sorted([*ROOT.glob("*.md"), *(ROOT / "docs").glob("*.md"), *ROOT.glob("*/README.md")])


def test_tables_match_the_results():
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "tables.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout


@pytest.mark.parametrize("document", DOCUMENTS, ids=lambda p: str(p.relative_to(ROOT)))
def test_links_lead_somewhere(document):
    text = document.read_text(encoding="utf-8")
    for target in re.findall(r"\]\(([^)]+)\)", text):
        if target.startswith("http"):
            continue
        path, _, anchor = target.partition("#")
        file = (document.parent / path).resolve() if path else document
        assert file.exists(), target
        if anchor:
            heads = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.M)
            slugs = {re.sub(r"[^\w\- ]", "", h).lower().replace(" ", "-") for h in heads}
            assert anchor in slugs, target


@pytest.mark.parametrize("seed", [94, 95, 96, 97])
def test_locked_tasks_give_the_reported_denominators(seed):
    lock = json.loads(gzip.decompress((TRANSFER / f"lock-{seed}.json.gz").read_bytes()))
    index = {name: i for i, name in enumerate(lock["columns"])}
    cells = Counter(tuple(r[index[c]] for c in ("kind", "origin", "cell")) for r in lock["rows"])
    file = next(TRANSFER.glob(f"check-0.?-seeds-*{seed}*.json"))
    measures = [m for m in json.loads(file.read_text())["measures"] if m["seed"] == seed]
    assert len(measures) == 16
    for locked, m in zip(lock["measures"], measures, strict=True):
        assert m["denominator"] == locked["denominator"]
        assert m["denominator"] == cells[m["kind"], m["origin"], m["cell"]]


def test_no_held_out_conflict_leaked_into_training():
    files = sorted((ROOT / "results").glob("III-A-2*/leakage-*.json"))
    assert len(files) == 10
    for file in files:
        streams = json.loads(file.read_text())["streams"]
        assert all(s["leakage"] == 0 and s["counts"]["questions"] == 384_000 for s in streams)
        assert all(s["counts"]["label and solver disagree"] == 0 for s in streams)


@pytest.mark.parametrize("label", ["0-3"])
def test_main_experiment_used_the_locked_tasks(label):
    with (TRANSFER / f"conclusions-seeds-{label}.csv").open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["kind"] == r["held out"]]
    compared = 0
    for seed in json.loads((TRANSFER / f"conclusions-seeds-{label}.json").read_text())["seeds"]:
        lock = json.loads(gzip.decompress((TRANSFER / f"lock-{seed}.json.gz").read_bytes()))
        want = {(m["kind"], m["origin"], m["cell"]): m["denominator"] for m in lock["measures"]}
        for r in rows:
            if int(r["seed"]) == seed and r["origin"] != "clean":
                assert int(r["denominator"]) == want[r["kind"], r["origin"], r["cell"]]
                compared += 1
    assert compared == 4 * 6 * 12  # seeds, five gates and the ideal reader, cells


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_every_gate_answered_the_locked_tasks(seed):
    lock = json.loads(gzip.decompress((TRANSFER / f"lock-{seed}.json.gz").read_bytes()))
    index = {name: i for i, name in enumerate(lock["columns"])}
    shared = ("topic", "task", "kind", "origin", "built as")
    locked = {
        (*(str(r[index[c]]) for c in shared), r[index["cell"]] == "decidable"): (
            "" if r[index["level"]] is None else str(r[index["level"]]),
            r[index["evidence group"]],
            r[index["leaning towards the wrong note"]],
        )
        for r in lock["rows"]
    }
    table = AnswerTable.load(TRANSFER / "answers" / f"seed_{seed}.npz")
    wanted = (*shared, "decidable", "level", "evidence group", "leaning", "part", "gate")
    times: Counter[tuple[str, ...]] = Counter()
    for *task, can, level, group, leaning, part, gate in table.distinct(*wanted):
        if part == "exam" and "clean" not in task:
            assert locked[(*map(str, task), bool(can))] == (level, group, bool(leaning))
            times[gate] += 1
    assert times == dict.fromkeys(("ideal reader", "G1", "G2", "G3", "G4", "upper bound"), 11_520)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_answers_come_from_the_gates_checked_for_leakage(seed):
    streams = json.loads((TRANSFER / f"leakage-{seed}.json").read_text())["streams"]
    head = AnswerTable.load(TRANSFER / "answers" / f"seed_{seed}.npz").head
    assert head["seed"] == seed
    assert sorted(head["training streams"].values()) == sorted(s["digest"] for s in streams)
