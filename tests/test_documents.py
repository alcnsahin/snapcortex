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
from snapcortex.studies.transfer_decide import decide_from_counts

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


def test_conclusions_follow_from_the_published_counts():
    recorded = json.loads((TRANSFER / "conclusions-seeds-0-3.json").read_text())["conclusions"]
    again = decide_from_counts(TRANSFER, [0, 1, 2, 3])["conclusions"]
    assert list(again) == list(recorded)
    for name, c in again.items():
        for what, value in c.items():
            if what == "loss of natural success":  # recorded with one decimal per gate
                assert value == pytest.approx(recorded[name][what], abs=0.11)
            else:
                assert value == recorded[name][what], (name, what)
