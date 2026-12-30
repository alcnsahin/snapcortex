"""Study III-A-3: one question in five settings, seven streams, the lock and the exam."""

import copy
import gzip
import json
import random
from collections import Counter

import pytest
import torch

from conftest import RESULTS
from snapcortex._factor_names import (
    ARMS,
    CHAIN,
    CONTROL,
    E_FUNC,
    FORM_OF,
    FORMS,
    KIND_OF,
    N_CHAIN,
    N_FUNC,
    N_OLD,
    NEW_FUNCTION,
    OLD_FUNCTION,
    SETTINGS,
)
from snapcortex._transfer_names import CALLS, DECIDABLE, EQUAL, NO_SOURCE, UPPER
from snapcortex.coder import AbstainingCoder, trainable_copy
from snapcortex.factors import (
    CONFLICT,
    TWIN,
    SettingPools,
    clashing_facts,
    differences,
    draw_setting,
    fitting_programs,
    names_and_tasks,
    project_grid,
    setting_questions,
    together,
    write_function,
    write_rule,
)
from snapcortex.gate import Reader
from snapcortex.studies import factors_exam
from snapcortex.studies.answers import AnswerTable
from snapcortex.studies.factors_leakage import (
    FORMS_MIXED,
    allowed_settings,
    audit,
    solver_settings,
    summary,
    text_settings,
)
from snapcortex.training import factors as training
from snapcortex.transfer import EQUAL_LEVEL, TransferGate, chose_right, decide_transfer

FACTORS = RESULTS / "III-A-3"


def pretend_records(topics, seed=0):
    """Records as a coder with the measured success rates would earn them."""
    r, out = random.Random(seed), []
    for topic in topics:
        won, rows = {}, []
        for group in together(setting_questions(topic)):
            for u in group[0].uses:
                if u is not None and u not in won:
                    level = u[-1] if u[1] == "outdated" else EQUAL_LEVEL
                    rate = 0.86 if level == EQUAL_LEVEL else level / 100
                    won[u] = (sum(r.random() < rate for _ in range(12)), 12)
            rows.append([None if u is None else won[u] for u in group[0].uses])
        out.append(rows)
    return out


@pytest.fixture(scope="module")
def trained_on():
    topics = training.training_topics(5, parts=2, per_part=1, tasks=10)
    return training.with_setting_records(topics, pretend_records(topics))


@pytest.fixture(scope="module")
def pools(trained_on):
    return SettingPools(trained_on)


@pytest.fixture(scope="module")
def exam():
    topics = training.exam_topics("0.2", topics=2, tasks=6)
    return training.with_setting_records(topics, pretend_records(topics, 1))


# --- One question, five settings -----------------------------------------------------------------
def test_wording_of_the_three_forms():
    _, libraries = project_grid("wording", "train")
    x = copy.copy(libraries[0])
    x.name, x.wrap, x.out, x.quirk = "lib", "wrap", "out", "plain"
    x.functions = {"cap": "f", "rev": "g"}
    numbers = "numbers are passed as they are"
    texts = {f: write_rule(x, f).text for f in FORMS}
    assert texts == {
        NEW_FUNCTION: f"library lib: end with out(x) start with wrap(x). {numbers}",
        CHAIN: f"library lib: start with wrap(x) end with .out(). {numbers}",
        OLD_FUNCTION: f"library lib: call functions on x x n. {numbers}",
    }
    for form, calls in ((NEW_FUNCTION, ("f(x, n)", "g(x)")), (CHAIN, (".f(n)", ".g()"))):
        for key, call in zip(("cap", "rev"), calls, strict=True):
            assert write_function(x, key, form, 0).text.startswith(f"{call}: ")


def test_every_project_has_a_sibling_for_each_fact():
    for i in range(30):
        _, libraries = project_grid(str(i), "train")
        assert len(libraries) == 8
        for a in libraries:
            others = [b for b in libraries if b is not a]
            assert any(b.wrap == a.wrap and b.quirk != a.quirk for b in others)
            assert any(b.wrap != a.wrap and b.quirk == a.quirk for b in others)


@pytest.mark.parametrize("which", ["trained_on", "exam"])
def test_settings_differ_only_in_the_form_and_in_what_clashes(which, request):
    questions = request.getfixturevalue(which)
    found = differences(questions)
    assert len(found) == 10
    assert not any(found.values())
    for q in questions:
        assert {dict(n.traits)["form"] for n in q.notes} == {q.form}
        assert clashing_facts(q.notes) == ({q.about} if q.rival >= 0 else set())


def test_a_difference_would_be_noticed(exam):
    group = next(list(g) for g in together(exam) if g[0].rival >= 0)
    odd = copy.copy(group[1])
    odd.links = 1 - odd.links
    assert differences([group[0], odd, *group[2:]])["links"] == 1
    odd = copy.copy(group[1])
    odd.notes = [n for n in group[0].notes if n.key != "rule"] + odd.notes[-1:]
    assert any(differences([group[0], odd, *group[2:]]).values())
    with pytest.raises(ValueError, match="do not stand together"):
        list(together(group[1:]))


def test_every_task_comes_in_the_same_conditions(exam):
    made = Counter((q.setting, q.kind, q.condition) for q in exam)
    assert len(made) == 3 + 5 * 2 * 3
    assert set(made.values()) == {2 * 6}


def test_a_conflict_is_open_until_a_rule_note_is_dropped(exam):
    for q in (q for q in exam if q.rival >= 0):
        assert len(fitting_programs(q.notes, q.task.program)) == 2
        left = [n for j, n in enumerate(q.notes) if j != q.rival]
        assert len(fitting_programs(left, q.task.program)) == 1
        rules = [n for n in q.notes if n.key != "rule"]
        assert fitting_programs(rules, q.task.program) is None


def test_erased_sources(exam):
    for q in (q for q in exam if q.rival >= 0):
        pair = {q.rival, q.partner}
        assert (q.condition == NO_SOURCE) == (set(q.dark) == pair) == (q.cell == NO_SOURCE)
        assert all((q.records[j] is None) == (j in q.dark) for j in range(len(q.notes)))


def test_the_exam_shares_nothing_with_training(trained_on, exam):
    a, b = names_and_tasks(trained_on), names_and_tasks(exam)
    assert a[0]
    assert a[1]
    assert not a[0] & b[0]
    assert not a[1] & b[1]


@pytest.mark.parametrize(
    ("version", "seed"),
    [("0.2", 98), ("0.2", 99), ("1.0", 20), ("1.0-replication", 27), ("III-B-0.2", 101)],
)
def test_published_locks_list_these_tasks(version, seed):
    folder = RESULTS / "III-B" if version.startswith("III-B") else FACTORS
    lock = json.loads(gzip.decompress((folder / f"lock-{seed}.json.gz").read_bytes()))
    questions = [q for t in training.exam_topics(version, 3) for q in setting_questions(t)]
    firsts = [g[0] for g in together(questions) if g[0].rival >= 0]
    assert [row[:6] for row in lock["rows"][: len(firsts)]] == [
        [i, q.topic, q.number, q.kind, q.level, q.condition] for i, q in enumerate(firsts)
    ]


# --- Streams and leakage -------------------------------------------------------------------------
def test_arms_differ_only_where_a_conflict_is_written(pools):
    seen = Counter()
    for position in range(400):
        drawn = {arm: draw_setting(pools, 5, arm, position) for arm in ARMS}
        questions = [d.question for d in drawn.values()]
        assert len({(q.task.text, repr(q.records), len(q.notes)) for q in questions}) == 1
        assert len({d.lacking for d in drawn.values()}) == 1
        assert all(torch.equal(q.links, questions[0].links) for q in questions)
        if drawn[UPPER].how == CONFLICT:
            seen[drawn[UPPER].question.setting] += 1
            assert all(drawn[s].question.setting == s for s in SETTINGS)
            twin = drawn[CONTROL]
            assert twin.how == TWIN
            assert twin.question.form == drawn[UPPER].question.form
            fits = fitting_programs(twin.question.notes, twin.question.task.program)
            assert fits is None if twin.lacking else len(fits) == 1
        else:
            assert len({id(q) for q in questions}) == 1
    assert set(seen) == set(SETTINGS)
    assert 0.38 < sum(seen.values()) / 400 < 0.54


def test_no_stream_shows_what_it_must_not(pools):
    streams = [audit(pools, 5, arm, 500) for arm in ARMS]
    found = summary(pools, streams)
    assert found["leakage"] == 0
    assert found["same tasks and sources in all streams"]
    assert found["same conflict-free questions in all streams"]
    for arm, x in zip(ARMS, streams, strict=True):
        assert set(x["conflicts seen in the text"]) == allowed_settings(arm)
    assert len({x["digest"] for x in streams}) == len(ARMS)


def test_the_audit_would_notice(pools, trained_on):
    for q in (q for q in trained_on if q.rival >= 0):
        assert text_settings(q) == {q.setting} == solver_settings(q)[0]
    swapped = copy.copy(pools)
    swapped.tasks = {
        key: [[[g[1], *g[1:]] if len(key) > 1 else g for g in task] for task in tasks]
        for key, tasks in pools.tasks.items()
    }
    assert audit(swapped, 5, N_FUNC, 300)["leakage"] > 0


def test_the_text_check_reads_rival_functions_and_mixed_forms(exam):
    by = {q.setting: q for q in next(g for g in together(exam) if g[0].rival >= 0)}
    q = copy.copy(by[N_FUNC])
    function = next(n for n in q.notes if n.key != "rule")
    q.notes = [*q.notes, function]
    assert "function name" in text_settings(q)
    q.notes = [*by[N_FUNC].notes[:-1], by[N_CHAIN].notes[-1]]
    assert FORMS_MIXED in text_settings(q)


def test_no_training_if_a_stream_leaks(tiny_brain, tiny_codecs, pools, monkeypatch):
    monkeypatch.setattr(training, "audit", lambda *a: {"leakage": 1})
    with pytest.raises(ValueError, match="must not show"):
        training.train(tiny_brain, tiny_codecs, pools, 5, N_OLD, steps=1)


def test_training_is_repeatable(tiny_brain, tiny_codecs, pools):
    a, b = (
        training.train(tiny_brain, tiny_codecs, pools, 5, arm, steps=2)[0].state_dict()
        for arm in (E_FUNC, E_FUNC)
    )
    assert all(torch.equal(v, b[k]) for k, v in a.items())


# --- Records, lock and exam ----------------------------------------------------------------------
def test_records_are_earned_once_per_question(tiny_brain, tiny_codecs):
    torch.manual_seed(0)
    coder = AbstainingCoder(trainable_copy(tiny_brain)).eval()
    topics = training.exam_topics("0.2", topics=1, tasks=1)
    reader = Reader(tiny_brain, tiny_codecs)
    got = training.earn_setting_records(coder, reader, topics, "test-5")
    assert len(got[0]) == 1 + 2 * 3
    questions = training.with_setting_records(topics, json.loads(json.dumps(got)))
    assert all(r is None or r[1] == 12 for q in questions for r in q.records)
    assert differences(questions)["records"] == 0
    got[0][0], got[0][2] = got[0][2], got[0][0]  # the third one has erased sources
    with pytest.raises(ValueError, match="other questions"):
        training.with_setting_records(topics, got)


def test_the_lock_notices_any_change(exam):
    lock = json.loads(json.dumps(factors_exam.make_lock(98, exam)))
    factors_exam.compare_with_lock(lock, exam)
    assert len(lock["measures"]) == 40
    assert len(lock["rows"]) == sum(q.rival >= 0 for q in exam) / 5
    by_setting = {s: [] for s in SETTINGS}
    for m in lock["measures"]:
        by_setting[m["setting"]].append(m["denominator"])
    assert len({tuple(v) for v in by_setting.values()}) == 1
    q = next(q for q in exam if q.rival >= 0)
    q.cell, before = "another cell", q.cell
    with pytest.raises(ValueError, match="differs from its lock"):
        factors_exam.compare_with_lock(lock, exam)
    q.cell = before
    lock["digest of the content"]["records"] = "x"
    with pytest.raises(ValueError, match="records differ"):
        factors_exam.compare_with_lock(lock, exam)


def test_an_exam_records_what_the_gates_do(brain, codecs, exam, tmp_path):
    lock = json.loads(json.dumps(factors_exam.make_lock(98, exam)))
    gates = {}

    def load(arm):
        torch.manual_seed(len(gates))
        gates[arm] = TransferGate(128).eval()
        config = {"name": arm, "seed": 98, "steps": 0, "training stream": "x"}
        return gates[arm], config

    reader = Reader(brain, codecs)
    factors_exam.take_exam(reader, exam, lock, load).save(tmp_path / "seed_98.npz")
    table = AnswerTable.load(tmp_path / "seed_98.npz")
    assert len(table) == 7 * len(exam)
    measures = factors_exam.check_upper_bound(table)
    assert len(measures) == 40
    for m in measures:
        parts = ("chose the right note", "did not choose the right note", "refused")
        assert sum(m[k] for k in parts) == m["denominator"]
    decisions = decide_transfer(gates[N_OLD], exam, *factors_exam.look(reader, exam))
    rows = table.where(gate=N_OLD)
    right = [chose_right(q, sent) for q, (sent, _) in zip(exam, decisions, strict=True)]
    assert table.columns["right"][rows].tolist() == right
    assert table.columns["refused"][rows].tolist() == [s > 0.5 for _, s in decisions]
    lock["seed"] = 99
    with pytest.raises(ValueError, match="this is the gate"):
        factors_exam.take_exam(reader, exam, lock, load)


@pytest.mark.parametrize("seed", [98, 99])
def test_the_published_check_follows_from_its_answers(seed):
    table = AnswerTable.load(FACTORS / "answers" / f"seed_{seed}.npz")
    check = json.loads((FACTORS / "check-0.2-seeds-98-99.json").read_text())["measures"]
    published = [m for m in check if m["seed"] == seed]
    found = factors_exam.check_upper_bound(table)
    assert [m | {"percent": pytest.approx(m["percent"])} for m in published] == found


def test_names_of_the_settings():
    assert [FORM_OF[s] for s in SETTINGS[:4]] == [NEW_FUNCTION, CHAIN] * 2
    assert [k for k, v in KIND_OF.items() if v == CALLS] == list(SETTINGS[2:4])
    assert {DECIDABLE, NO_SOURCE, EQUAL}.isdisjoint(SETTINGS)
