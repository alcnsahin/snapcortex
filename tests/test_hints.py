"""Study III-B: hints that plug into a frozen gate, the notebook, and the check that failed."""

import gzip
import json
import subprocess
import sys
from collections import Counter

import pytest
import torch

from conftest import RESULTS
from snapcortex import hints
from snapcortex._factor_names import FORMS, N_OLD
from snapcortex._transfer_names import CUT, DECIDABLE
from snapcortex.factors import SettingPools
from snapcortex.gate import Reader
from snapcortex.studies import factors_exam, hints_check, hints_exam
from snapcortex.studies.answers import AnswerTable
from snapcortex.studies.transfer_exam import look
from snapcortex.training import factors, transfer
from snapcortex.training import hints as training
from snapcortex.transfer import NOT_ENOUGH, TransferGate, decide_transfer
from test_factor_settings import pretend_records

HINTS = RESULTS / "III-B"


@pytest.fixture(scope="module")
def questions():
    topics = training.notebook_topics(100, parts=1, per_part=3, tasks=10)
    return factors.with_setting_records(topics, pretend_records(topics))


@pytest.fixture(scope="module")
def gate(tiny_brain):
    torch.manual_seed(3)
    return TransferGate(tiny_brain.d).eval()


@pytest.fixture(scope="module")
def reader(tiny_brain, tiny_codecs):
    return Reader(tiny_brain, tiny_codecs)


def test_the_two_writings_share_no_direction():
    a, b = hints.directions(100)
    assert a.shape == b.shape == (hints.WIDTH, hints.SIZE)
    assert (a.T @ b).abs().max() < 1e-5
    assert torch.allclose(a.T @ a, torch.eye(hints.SIZE), atol=1e-5)
    assert torch.equal(a, hints.directions(100)[0])
    assert not torch.allclose(a, hints.directions(101)[0])


def test_a_hint_sits_on_every_rule_note_and_leaves_no_trace(questions, gate, reader):
    some = [q for q in questions if q.rival >= 0][:20] + [q for q in questions if q.rival < 0][:20]
    seen, before = look(reader, some), hints.gate_digest(gate)
    vector = torch.randn(hints.WIDTH, generator=torch.Generator().manual_seed(1))
    plain = decide_transfer(gate, some, *seen)
    assert hints.decide_with_hint(gate, some, *seen) == plain
    hinted = hints.decide_with_hint(gate, some, *seen, vector)
    for q, a, b in zip(some, plain, hinted, strict=True):
        # Without a rule note the hint is silent; with one it works, conflict or not.
        assert (a[1] != b[1]) == any(n.key == "rule" for n in q.notes)
    at = hints.rule_notes(some, 40)
    with pytest.raises(ZeroDivisionError), hints.plugged(gate, at, vector):
        raise ZeroDivisionError
    assert decide_transfer(gate, some, *seen) == plain
    assert hints.gate_digest(gate) == before


def test_what_counts_as_right(questions):
    clash = next(q for q in questions if q.rival >= 0 and q.cell == DECIDABLE)
    good = sorted(clash.right_notes())
    assert training.is_right(clash, (good, CUT))
    assert not training.is_right(clash, (good, 0.51))
    assert not training.is_right(clash, ([clash.rival], 0.1))
    dark = next(q for q in questions if q.cell in NOT_ENOUGH)
    assert training.is_right(dark, ([], 0.51))
    assert not training.is_right(dark, (sorted(dark.right_notes()), CUT))


def test_a_notebook_holds_its_lesson_only(questions, gate, reader, monkeypatch):
    # An untrained gate refuses everything or nothing; let every third decision be a refusal.
    def guess(_gate, asked, *_):
        return [(sorted(q.right_notes()), float(i % 3 == 0)) for i, q in enumerate(asked)]

    monkeypatch.setattr(training, "decide_with_hint", guess)
    rows, counts = training.write_notebook(gate, reader, questions, "E-func", 5, pages=40)
    why = Counter(x for _, x in rows)
    assert why == {training.WRONG: 40, training.RIGHT: 20, training.RIGHT_CALM: 20}
    assert len({i for i, _ in rows}) == len(rows)
    assert not any(training.audit_notebook(questions, rows, "E-func").values())
    for i, x in rows:
        q = questions[i]
        assert q.setting == "E-func" if q.rival >= 0 else q.setting in FORMS
        assert (q.rival < 0) == (x == training.RIGHT_CALM)
    assert sum(counts[k] for k in counts if k.startswith("candidates")) >= len(rows)
    again = training.write_notebook(gate, reader, questions, "E-func", 5, pages=40)
    assert (rows, counts) == again


def test_the_audit_of_a_notebook_would_notice(questions):
    other = next(i for i, q in enumerate(questions) if q.setting == "N-chain" and q.rival >= 0)
    found = training.audit_notebook(questions, [(other, training.WRONG)], "E-func")
    assert found["not allowed, in the text"] == found["not allowed, in the solver"] == 1
    misled = [i for i, q in enumerate(questions) if training.misled(q)]
    assert misled, "the sources mislead now and then"
    rows = [(misled[0], training.WRONG)]
    lesson = questions[misled[0]].setting
    assert training.audit_notebook(questions, rows, lesson)["misleading sources"] == 1


def test_learning_changes_the_hint_and_not_the_gate(questions, gate, tiny_brain, tiny_codecs):
    lesson = [i for i, q in enumerate(questions) if q.setting == "N-func" and q.rival >= 0]
    calm = [i for i, q in enumerate(questions) if q.rival < 0]
    rows = [(i, training.WRONG) for i in lesson[:20]] + [
        (i, training.RIGHT_CALM) for i in calm[:20]
    ]
    before = hints.gate_digest(gate)
    args = (gate, tiny_brain, tiny_codecs, questions, rows, 100, "N-func", 3)
    first, curves = training.learn(*args)
    second, _ = training.learn(*args)
    assert hints.gate_digest(gate) == before
    assert len(first) == len(curves) == 2
    assert all(x.shape == (hints.SIZE,) and x.abs().max() > 0 for x in first)
    assert all(torch.equal(a, b) for a, b in zip(first, second, strict=True))


def test_steps_written_together_are_the_steps_written_alone(questions, tiny_brain):
    alone, together = transfer.Written(tiny_brain), transfer.Written(tiny_brain)
    for q, got in zip(questions[:6], together.all_steps(questions[:6]), strict=True):
        assert torch.allclose(got, alone.steps(q), atol=1e-5)


def test_the_exam_asks_each_hint_in_its_own_lesson_only(gate, reader):
    topics = factors.exam_topics(hints_check.PROTOCOL, topics=2, tasks=6)
    asked = factors.with_setting_records(topics, pretend_records(topics))
    lock = factors_exam.make_lock(100, asked)
    vectors = {
        (lesson, w): torch.randn(hints.SIZE)
        for lesson in hints_check.LESSONS
        for w in hints_check.WRITINGS
    }
    table = hints_exam.take_exam(reader, asked, lock, gate, vectors)
    pairs = set(table.distinct("setting", "hint"))
    assert pairs == set(hints_check.STATES)
    assert (N_OLD, "none") in pairs
    assert "clean" not in {o for (o,) in table.distinct("origin")}
    assert len(hints_check.measures(table)) == 72
    lock["rows"][0][2] += 1
    with pytest.raises(ValueError, match="differs from its lock"):
        hints_exam.take_exam(reader, asked, lock, gate, vectors)


def test_hints_of_another_gate_are_refused(tmp_path):
    from safetensors.torch import save_file

    facts = {"seed": 100, "lesson": "N-func", "gate": "a"}
    file = tmp_path / training.hint_file("N-func", 100)
    save_file({"first writing": torch.zeros(64)}, file, metadata={"config": json.dumps(facts)})
    with pytest.raises(ValueError, match="another gate"):
        hints_exam.load_hints(tmp_path, 100, "b")


# --- The recorded check --------------------------------------------------------------------------
def test_the_published_check_follows_from_its_answers():
    file = HINTS / "check-0.2-seeds-100-101.json"
    got = hints_check.check(HINTS / "answers")
    assert json.loads(json.dumps(got)) == json.loads(file.read_text(encoding="utf-8"))
    assert (got["measures"], got["passed"]) == (144, 136)
    assert got["outcome"] == hints_check.FAILED
    assert {m["seed"] for m in got["failed"]} == {101}


def test_nothing_is_rounded_up():
    from fractions import Fraction

    assert hints_check.passes("justified refusal", Fraction(560, 800))
    assert not hints_check.passes("justified refusal", Fraction(559, 799))
    assert hints_check.passes("needless refusal", Fraction(10, 100))
    assert not hints_check.passes("needless refusal", Fraction(1001, 10_000))


@pytest.mark.parametrize("seed", hints_check.SEEDS)
def test_the_check_used_the_locked_tasks(seed):
    lock = json.loads(gzip.decompress((HINTS / f"lock-{seed}.json.gz").read_bytes()))
    index = {name: i for i, name in enumerate(lock["columns"])}
    shared = ("topic", "task", "origin", "level", "built as")
    locked = {
        tuple("" if r[index[c]] is None else str(r[index[c]]) for c in shared): (
            r[index["cell"]] == DECIDABLE,
            r[index["evidence group"]],
            r[index["leaning towards the wrong note"]],
        )
        for r in lock["rows"]
    }
    assert len(locked) == 5_760
    table = AnswerTable.load(HINTS / "answers" / f"seed_{seed}.npz")
    assert table.head["denominators"] == lock["measures"]
    times: Counter[tuple[str, str]] = Counter()
    more = ("decidable", "evidence group", "leaning", "setting", "hint")
    for *task, can, group, leaning, setting, hint in table.distinct(*shared, *more):
        assert locked[tuple(map(str, task))] == (bool(can), group, bool(leaning))
        times[setting, hint] += 1
    assert times == dict.fromkeys(hints_check.STATES, 5_760)


@pytest.mark.parametrize("seed", hints_check.SEEDS)
def test_nothing_leaked_into_the_gate_or_the_notebooks(seed):
    streams = json.loads((HINTS / f"leakage-{seed}.json").read_text())["streams"]
    seen = {s["arm"]: set(s["conflicts seen in the text"]) for s in streams}
    assert seen[N_OLD] == {N_OLD}
    assert all(s["leakage"] == 0 for s in streams)
    books = json.loads(gzip.decompress((HINTS / f"notebooks-{seed}.json.gz").read_bytes()))
    gate = AnswerTable.load(HINTS / "answers" / f"seed_{seed}.npz").head["gate"]
    assert [b["lesson"] for b in books["notebooks"]] == list(training.LESSONS)
    for b in books["notebooks"]:
        assert b["gate"] == gate
        assert not any(b["audit"].values())
        why = Counter(x for _, x in b["pages"])
        assert why == {training.WRONG: 1500, training.RIGHT: 750, training.RIGHT_CALM: 750}


def test_counting_needs_no_torch():
    code = "import sys; sys.modules['torch'] = None; import snapcortex.studies.hints_check"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_the_gate_of_the_study_is_the_old_form_gate(questions):
    """The stream of the starting gate shows conflicts in the old function form only."""
    from snapcortex.studies.factors_leakage import audit

    found = audit(SettingPools(questions), 100, N_OLD, 400)
    assert set(found["conflicts seen in the text"]) == {N_OLD}
    assert found["leakage"] == 0
