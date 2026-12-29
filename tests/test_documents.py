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
from snapcortex._factor_names import ARMS, SETTINGS
from snapcortex._transfer_names import UPPER
from snapcortex.studies.answers import AnswerTable
from snapcortex.studies.factors_decide import SettingAnswers

TRANSFER = ROOT / "results" / "III-A-2-N"
FACTORS = ROOT / "results" / "III-A-3"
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
    assert len(files) == 14
    for file in files:
        streams = json.loads(file.read_text())["streams"]
        assert all(s["leakage"] == 0 and s["counts"]["questions"] == 384_000 for s in streams)
        assert all(s["counts"]["label and solver disagree"] == 0 for s in streams)


@pytest.mark.parametrize("label", ["0-3", "4-7"])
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


@pytest.mark.parametrize("seed", range(8))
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


@pytest.mark.parametrize("seed", range(8))
def test_answers_come_from_the_gates_checked_for_leakage(seed):
    streams = json.loads((TRANSFER / f"leakage-{seed}.json").read_text())["streams"]
    head = AnswerTable.load(TRANSFER / "answers" / f"seed_{seed}.npz").head
    assert head["seed"] == seed
    assert sorted(head["training streams"].values()) == sorted(s["digest"] for s in streams)


@pytest.mark.parametrize("seed", [98, 99])
def test_check_of_the_five_settings_follows_from_the_answers(seed):
    answers = SettingAnswers(AnswerTable.load(FACTORS / "answers" / f"seed_{seed}.npz"))
    answers.compare_with_lock()
    lock = json.loads(gzip.decompress((FACTORS / f"lock-{seed}.json.gz").read_bytes()))
    assert answers.table.head["denominators"] == lock["measures"]
    index = {name: i for i, name in enumerate(lock["columns"])}
    cells = Counter((r[index["origin"]], r[index["cell"]]) for r in lock["rows"])
    check = json.loads((FACTORS / "check-0.2-seeds-98-99.json").read_text())["measures"]
    measures = [m for m in check if m["seed"] == seed]
    assert len(measures) == 40
    for m in measures:
        assert m["denominator"] == cells[m["origin"], m["cell"]]
        where = m["setting"], m["origin"], m["cell"]
        assert answers.measure(UPPER, *where, m["criterion"]) == pytest.approx(m["percent"])
        assert m["pass"]


@pytest.mark.parametrize("seed", [20, 21, 22, 23])
def test_every_gate_answered_the_locked_tasks_in_every_setting(seed):
    lock = json.loads(gzip.decompress((FACTORS / f"lock-{seed}.json.gz").read_bytes()))
    index = {name: i for i, name in enumerate(lock["columns"])}
    shared = ("topic", "task", "origin", "built as")
    locked = {
        (
            *(str(r[index[c]]) for c in shared),
            "" if r[index["level"]] is None else r[index["level"]],
        ): (
            r[index["cell"]] == "decidable",
            r[index["evidence group"]],
            r[index["leaning towards the wrong note"]],
        )
        for r in lock["rows"]
    }
    locked = {tuple(map(str, k)): v for k, v in locked.items()}
    assert len(locked) == len(lock["rows"]) == 5_760
    table = AnswerTable.load(FACTORS / "answers" / f"seed_{seed}.npz")
    assert table.head["seed"] == seed
    assert table.head["denominators"] == lock["measures"]
    wanted = (*shared, "level", "decidable", "evidence group", "leaning", "setting", "gate")
    times: Counter[tuple[str, str]] = Counter()
    for *task, can, group, leaning, setting, gate in table.distinct(*wanted):
        if "clean" not in task:
            assert locked[tuple(map(str, task))] == (bool(can), group, bool(leaning))
            times[setting, gate] += 1
    assert times == {(s, g): 5_760 for s in SETTINGS for g in ARMS}
    streams = json.loads((FACTORS / f"leakage-{seed}.json").read_text())["streams"]
    trained = {g: x["training stream"] for g, x in table.head["gates"].items()}
    assert trained == {s["arm"]: s["digest"] for s in streams}


@pytest.mark.parametrize("seed", [20, 21, 22, 23, 98, 99])
def test_each_arm_sees_conflicts_in_its_own_setting_only(seed):
    found = json.loads((FACTORS / f"leakage-{seed}.json").read_text())
    seen = {s["arm"]: set(s["conflicts seen in the text"]) for s in found["streams"]}
    assert list(seen) == list(ARMS)
    assert seen == {s: {s} for s in SETTINGS} | {UPPER: set(SETTINGS), "control": set()}
    assert len({s["digest of tasks and sources"] for s in found["streams"]}) == 1
    assert all(s["leakage"] == 0 for s in found["streams"])
