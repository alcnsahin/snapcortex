"""The recorded results: conclusions are recomputed, exams are rebuilt and compared."""

import csv
import json
import random

import numpy as np
import pytest
import torch

from conftest import PACKS, RESULTS, WEIGHTS
from snapcortex import cli
from snapcortex.studies import statistics as stats
from snapcortex.studies.answers import AnswerTable, percent
from snapcortex.studies.asking import BATCH, deal
from snapcortex.studies.conflict_exam import build_exam, take_exam
from snapcortex.studies.signs_exam import take_exam as take_signs_exam
from snapcortex.weights import load_abstaining

FIRST, SECOND = (0, 1, 2, 3), (4, 5, 6, 7)


@pytest.mark.parametrize(
    ("study", "seeds"),
    [
        *((s, x) for s in (*cli.STUDIES, cli.TRANSFER) for x in (FIRST, SECOND)),
        *((cli.FACTORS, x) for x in ((20, 21, 22, 23), (24, 25, 26, 27))),
    ],
)
def test_conclusions_follow_from_the_recorded_answers(study, seeds):
    file = RESULTS / study / f"conclusions-seeds-{seeds[0]}-{seeds[-1]}.json"
    got = cli.conclusions(study, RESULTS, seeds)
    measures = got.pop("measures")
    assert json.loads(json.dumps(got)) == json.loads(file.read_text(encoding="utf-8"))
    with file.with_suffix(".csv").open(newline="", encoding="utf-8") as f:
        published = [tuple(r.items()) for r in csv.DictReader(f)]
    again = [tuple((k, "" if v is None else str(v)) for k, v in r.items()) for r in measures]
    assert sorted(again) == sorted(published)


@pytest.mark.parametrize("study", cli.STUDIES)
def test_replication_reached_the_same_conclusions(study):
    first, second = (
        json.loads((RESULTS / study / f"conclusions-seeds-{x}.json").read_text(encoding="utf-8"))
        for x in ("0-3", "4-7")
    )
    assert first["validity"]["exam valid"]
    assert second["validity"]["exam valid"]
    a, b = ({k: v["conclusion"] for k, v in x["conclusions"].items()} for x in (first, second))
    assert a.keys() == b.keys()
    changed = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    # Three side claims of III-A-1.1 were open after four seeds and supported in the replication.
    assert len(changed) == (3 if study == "III-A-1.1" else 0)
    assert set(changed.values()) <= {("inconclusive", "supported")}


def test_what_changed_in_the_replication_of_near_transfer():
    first, second = (cli.conclusions(cli.TRANSFER, RESULTS, x) for x in (FIRST, SECOND))
    a, b = ({k: v["conclusion"] for k, v in x["conclusions"].items()} for x in (first, second))
    assert {k: (a[k], b[k]) for k in a if a[k] != b[k] and not k.startswith("near transfer")} == {
        "S-b, number rule": ("not supported", "inconclusive"),
        "S-d, number rule held out": ("supported", "inconclusive"),
    }
    assert all(v.startswith("not claimed") for x in (a, b) for k, v in x.items() if "near" in k)


def test_the_replication_of_kind_or_form_reached_the_same_decisions():
    first, second = (
        json.loads((RESULTS / cli.FACTORS / f"conclusions-seeds-{x}.json").read_text())
        for x in ("20-23", "24-27")
    )
    assert first["conclusions"] == second["conclusions"]
    a, b = ({k: v["conclusion"] for k, v in x["transitions"].items()} for x in (first, second))
    assert a == b
    assert sorted(a.values()) == ["failed"] * 2 + ["inconclusive"] * 2 + ["passed"] * 12


def test_a_piece_of_the_conflict_exam_repeats_the_recorded_answers(brain, codecs):
    """Three topics of III-C, built, asked and run again, against seed 0 of arm C1."""
    items = build_exam(brain, codecs, None, topics=3)
    coder = load_abstaining(WEIGHTS / "conflict" / "c1_0.safetensors", brain)
    new = take_exam(coder, items, "C1_0")
    old = AnswerTable.load(RESULTS / "III-C" / "answers" / "C1_0.npz")
    same = 0
    for exam, topic, task, kind in new.distinct("exam", "topic", "task", "kind"):
        here = {"exam": exam, "topic": topic, "task": task, "kind": kind}
        a, b = new.where(**here), old.where(**here)
        assert a.sum() == b.sum() == 1
        same += all(
            new.names[c][new.columns[c][a][0]] == old.names[c][old.columns[c][b][0]]
            for c in ("outcome", "choice")
        )
    assert len(new) >= 700
    # Another processor may round differently and change a rare answer.
    assert same >= 0.99 * len(new)
    assert new.head["weights unchanged"]
    assert new.head["batches with twins"] == 0


def test_signs_repeat_the_recorded_scores(brain, codecs, coder):
    recorded = json.loads((RESULTS / "II-1.0" / "seed-0.json").read_text(encoding="utf-8"))
    got = take_signs_exam(brain, codecs, coder, PACKS, "pipe", 0)
    want = recorded["unseen notation"]
    assert got["correct notes, without signs"] == 0
    assert got["correct notes, with signs"] == pytest.approx(
        want["signs from the pack, correct notes"], abs=2.6
    )


def test_twins_never_share_a_batch():
    groups = [i // 6 for i in range(1500)]
    batches = deal(groups, "x")
    assert sorted(i for b in batches for i in b) == list(range(1500))
    assert all(len({groups[i] for i in b}) == len(b) <= BATCH for b in batches)
    assert batches == deal(groups, "x")


def test_answer_tables_survive_saving(tmp_path):
    rows = [
        {"topic": "3", "task": i, "kind": "a" if i % 2 else None, "ok": i % 3 == 0, "p": i / 7}
        for i in range(30)
    ]
    table = AnswerTable.from_rows({"n": 1}, rows, list(rows[0]))
    table.save(tmp_path / "t.npz")
    again = AnswerTable.load(tmp_path / "t.npz")
    assert again.head == {"n": 1}
    assert again.where(kind=None).sum() == 15
    assert not again.where(kind="b").any()
    assert again.distinct("topic", "kind") == [("3", ""), ("3", "a")]
    assert again.rate(again.where(topic="3"), again.columns["ok"]) == pytest.approx(33.3)
    assert percent(np.array([])) is None


def test_span_takes_the_wider_interval():
    noisy_topics = {s: {str(t): float(t % 2) * 100 for t in range(40)} for s in range(4)}
    a = stats.span(noisy_topics)
    assert a.seeds == [50.0] * 4
    assert a.high - a.low > 20
    noisy_seeds = {s: dict.fromkeys(map(str, range(40)), 10.0 * s) for s in range(4)}
    b = stats.span(noisy_seeds)
    assert b.mean == 15
    assert b.high - b.mean == pytest.approx(3.182 * np.std([0, 10, 20, 30], ddof=1) / 2, abs=0.1)
    assert (b.worst, b.largest) == (0, 30)


def test_differences_use_shared_topics_only():
    a, b = {0: {"1": 5.0, "2": 7.0}}, {0: {"2": 3.0, "3": 1.0}}
    assert stats.difference(a, b) == {0: {"2": 4.0}}
    assert stats.average([a, b]) == {0: {"2": 5.0}}
    assert stats.conclude(True, False) == "supported"
    assert stats.conclude(False, True) == "not supported"
    assert stats.conclude(False, False) == "inconclusive"


def test_exam_questions_do_not_depend_on_global_randomness(tiny_brain, tiny_codecs):
    from snapcortex.studies.conflict_exam import exam_digest

    random.seed(1)
    a = exam_digest(build_exam(tiny_brain, tiny_codecs, None, topics=1, tasks=3))
    random.seed(2)
    torch.manual_seed(5)
    assert a == exam_digest(build_exam(tiny_brain, tiny_codecs, None, topics=1, tasks=3))
