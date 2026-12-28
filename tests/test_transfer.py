"""The near-transfer study: questions, arms, leakage checks, lock, exam and decisions."""

import gzip
import json
import random
import subprocess
import sys
from collections import Counter

import pytest
import torch

from conftest import PACKS, RESULTS
from snapcortex._transfer_names import (
    ARMS,
    CALLS,
    CELLS,
    DECIDABLE,
    EQUAL,
    GROUPS,
    KINDS,
    NO_SOURCE,
    NUMBER,
    ORIGINS,
    OTHER,
    UPPER,
)
from snapcortex.coder import AbstainingCoder, trainable_copy
from snapcortex.conflicts import verdict
from snapcortex.gate import Reader
from snapcortex.studies import transfer_decide, transfer_exam
from snapcortex.studies.answers import AnswerTable
from snapcortex.studies.natural import natural_questions
from snapcortex.studies.transfer_leakage import (
    allowed_kinds,
    audit,
    changed_pairs,
    facts,
    solver_conflicts,
    text_conflicts,
)
from snapcortex.training import transfer as training
from snapcortex.transfer import (
    EQUAL_LEVEL,
    MADE_UP,
    TRANSFER_LEVELS,
    Pools,
    TransferGate,
    arms,
    build_conflicts,
    cell_of,
    chose_right,
    decide_transfer,
    draw,
    evidence_group,
)


def pretend_records(topics, seed=0):
    """Records as a coder with the measured success rates would earn them."""
    r, out = random.Random(seed), []
    for topic in topics:
        won = {}
        for q in topic.questions:
            for u in q.uses:
                if u is None or u in won:
                    continue
                level = u[-1] if u[1] == "outdated" else EQUAL_LEVEL
                rate = 0.86 if level == EQUAL_LEVEL else level / 100
                won[u] = (sum(r.random() < rate for _ in range(12)), 12)
        out.append([[None if u is None else won[u] for u in q.uses] for q in topic.questions])
    return out


@pytest.fixture(scope="module")
def topics():
    return training.training_topics(5, parts=2, per_part=1, per_kind=8)


@pytest.fixture(scope="module")
def pools(topics):
    return Pools(training.with_records(topics, pretend_records(topics)))


@pytest.fixture(scope="module")
def exam():
    made = transfer_exam.exam_topics("0.3", topics=2, tasks=6)
    return training.with_records(made, pretend_records(made, 1))


# --- Questions -----------------------------------------------------------------------------------
def test_rivals_differ_in_one_fact_only(exam):
    for q in exam:
        assert text_conflicts(q.notes) == ({q.about} if q.rival >= 0 else set())
        assert solver_conflicts(q) == ({q.about} if q.rival >= 0 else set())
        assert min(q.due) >= 0
        want = "ambiguous" if q.rival >= 0 else "unique"
        assert verdict(q.notes, q.library, q.task).kind == want


def test_every_task_comes_in_the_same_conditions(exam):
    made = Counter((q.about, q.kind, q.condition) for q in exam)
    assert len(made) == 2 * (1 + 2 * 3)
    assert set(made.values()) == {2 * 6}


def test_erased_and_equal_sources(exam):
    for q in (q for q in exam if q.rival >= 0):
        pair = {q.rival, q.partner}
        assert (q.condition == NO_SOURCE) == (set(q.dark) == pair)
        assert all((q.records[j] is None) == (j in q.dark) for j in range(len(q.notes)))
        if q.condition == NO_SOURCE:
            assert not q.links[list(pair)].any()
            assert q.cell == NO_SOURCE
    # Construction and ideal reader agree mostly, but not always; the cell follows the reader.
    agree = [q.cell == q.condition for q in exam if q.rival >= 0]
    assert 0.8 < sum(agree) / len(agree) <= 1


def test_evidence_groups(exam):
    for q in (q for q in exam if q.rival >= 0):
        group, _ = evidence_group(q)
        assert (group == GROUPS[0]) == (q.cell != DECIDABLE)


def test_outdated_notes_with_equal_sources_were_always_right():
    assert TRANSFER_LEVELS[EQUAL_LEVEL] > 1


@pytest.mark.parametrize(("version", "seed"), [("0.2", 94), ("0.3", 96)])
def test_published_locks_list_these_tasks(version, seed):
    path = RESULTS / "III-A-2-N" / f"lock-{seed}.json.gz"
    lock = json.loads(gzip.decompress(path.read_bytes()))
    made = transfer_exam.contested(
        [q for t in transfer_exam.exam_topics(version, 2) for q in t.questions]
    )
    wanted = [row[:7] for row in lock["rows"][: len(made)]]
    assert wanted == [
        [i, q.topic, q.number, q.about, q.kind, q.level, q.condition] for i, q in enumerate(made)
    ]


# --- Arms and leakage ----------------------------------------------------------------------------
def shown(d):
    q = d.question
    return [n.text for n in q.notes], q.due, q.records, d.lacking


def test_arms_differ_only_where_they_should(pools):
    for held_out in KINDS:
        changed = Counter()
        for position in range(400):
            g = {a: draw(pools, 5, held_out, a, position) for a in ARMS}
            assert len({d.lacking for d in g.values()}) == 1
            twin = g["G4"].how == "conflict-free twin"
            assert shown(g["G4"]) == shown(g["G1" if twin else "G2"])
            if g["G3"].how != "artificial":
                assert shown(g["G3"]) == shown(g["G2"])
            assert twin == (g["G3"].how == "artificial")
            assert not text_conflicts(g["G1"].question.notes)
            assert text_conflicts(g["G2"].question.notes) <= {OTHER[held_out]}
            changed["twin"] += twin
        assert changed["twin"] > 50


def test_an_artificial_conflict_is_only_a_made_up_one(pools):
    found = 0
    for position in range(300):
        d = draw(pools, 5, NUMBER, "G3", position)
        if d.how == "artificial":
            found += 1
            q = d.question
            assert text_conflicts(q.notes) == {MADE_UP}
            assert not solver_conflicts(q)
    assert found > 30


def test_no_arm_shows_what_it_must_not(pools):
    made = {(h, a): audit(pools, 5, h, a, 600) for h, a in arms()}
    assert len(made) == 9
    for result in made.values():
        counts = result["counts"]
        assert result["leakage"] == counts["function-name conflict"] == 0
        assert counts["label and solver disagree"] == 0
    assert len({x["counts"]["labelled not enough"] for x in made.values()}) == 1
    assert len({x["digest"] for x in made.values()}) == 9
    for h in KINDS:
        seen = {a: made[h, a]["counts"]["with a conflict"] for a in ARMS}
        assert seen["G1"] == 0
        assert seen["G2"] == seen["G3"] > 1.6 * seen["G4"] > 0


def test_the_audit_would_notice(pools):
    """The upper bound's stream does show the kind held out from the others."""
    kinds = set()
    for position in range(200):
        kinds |= text_conflicts(draw(pools, 5, None, UPPER, position).question.notes)
    assert kinds == set(KINDS)
    assert not kinds <= allowed_kinds(NUMBER, "G2")


@pytest.mark.parametrize("kind", [*KINDS, "function name"])
def test_changed_pairs(kind):
    for a, b in changed_pairs(random.Random(0), kind, 20):
        x, y = facts(a), facts(b)
        assert {k for k in x if x[k] != y[k]} == {kind}


def test_no_training_if_a_stream_leaks(tiny_brain, tiny_codecs, pools, monkeypatch):
    monkeypatch.setattr(training, "audit", lambda *a: {"leakage": 1})
    with pytest.raises(ValueError, match="must not show"):
        training.train(tiny_brain, tiny_codecs, pools, 5, NUMBER, "G2", steps=1)


# --- The gate ------------------------------------------------------------------------------------
def test_refusal_follows_the_weakest_pick():
    torch.manual_seed(0)
    gate = TransferGate(8)
    pick = torch.tensor([[[9.0, 0, 0, 0], [0.2, 0.1, 0, 0], [9.0, 0, 0, 0]]])
    has_step = torch.tensor([[True, True]])
    p = pick.softmax(-1)
    each = gate.doubt(torch.cat((p[..., :-1].topk(2, -1).values, p[..., -1:]), -1))[0, :, 0]
    assert gate._worst_doubt(pick, has_step, 3) == each[1]
    assert gate._worst_doubt(pick, torch.tensor([[True, False]]), 3) == each[0]


def test_training_is_repeatable_and_can_be_stored(tiny_brain, tiny_codecs, pools, tmp_path):
    from snapcortex.weights import load_transfer_gate, save_weights

    made = [
        training.train(tiny_brain, tiny_codecs, pools, 5, CALLS, "G3", steps=2)[0] for _ in "ab"
    ]
    a, b = (g.state_dict() for g in made)
    assert all(torch.equal(v, b[k]) for k, v in a.items())
    save_weights(made[0], tmp_path / "g.safetensors", "transfer gate", {"d_note": 128})
    loaded, _ = load_transfer_gate(tmp_path / "g.safetensors")
    assert all(torch.equal(v, a[k]) for k, v in loaded.state_dict().items())


def test_records_are_earned_and_stored(tiny_brain, tiny_codecs, tmp_path):
    torch.manual_seed(0)
    coder = AbstainingCoder(trainable_copy(tiny_brain)).eval()
    number = next(
        i for i in range(50) if build_conflicts(f"2N-5-{i}", i, "train", 1, training=True)
    )
    topic = build_conflicts(f"2N-5-{number}", number, "train", 1, training=True)
    got = training.earn_topic_records(coder, Reader(tiny_brain, tiny_codecs), [topic], "train-5")
    (tmp_path / "coder").write_bytes(b"x")
    training.save_records(tmp_path / "r.json", 5, tmp_path / "coder", got)
    stored = training.load_records(tmp_path / "r.json", 5)["records"]
    before = [q.records for q in topic.questions]
    questions = training.with_records([topic], stored)
    assert [q.records for q in questions] == before
    assert all(r is None or r[1] == 12 for q in questions for r in q.records)
    with pytest.raises(ValueError, match="not 6"):
        training.load_records(tmp_path / "r.json", 6)


def test_records_of_other_questions_are_refused(topics):
    wrong = pretend_records(topics)
    wrong[0][0], wrong[0][1] = wrong[0][1][:1], wrong[0][0]
    with pytest.raises(ValueError, match=r"other questions|shorter|longer"):
        training.with_records(topics, wrong)


# --- Lock, check and exam ------------------------------------------------------------------------
def test_the_lock_notices_any_change(exam):
    lock = json.loads(json.dumps(transfer_exam.make_lock(96, exam)))
    transfer_exam.compare_with_lock(lock, exam)
    assert len(lock["measures"]) == 16
    assert sum(m["denominator"] for m in lock["measures"]) == sum(
        1 + (q.cell == DECIDABLE) for q in transfer_exam.contested(exam)
    )
    q = next(q for q in exam if q.cell == DECIDABLE and q.rival >= 0)
    q.cell = EQUAL
    with pytest.raises(ValueError, match="differs from its lock"):
        transfer_exam.compare_with_lock(lock, exam)
    q.cell = cell_of(q)


def test_check_counts_every_task_once(exam):
    lock = transfer_exam.make_lock(96, exam)
    contested = transfer_exam.contested(exam)
    perfect = [
        (sorted(q.right_notes()), 0.0) if q.cell == DECIDABLE else ([], 1.0) for q in contested
    ]
    got = transfer_exam.check_upper_bound(lock, exam, perfect)
    assert all(m["pass"] for m in got)
    # At exactly 0.5 the gate answers; sending both notes is not a choice.
    both = [([q.rival, q.partner], 0.5) for q in contested]
    for m in transfer_exam.check_upper_bound(lock, exam, both):
        assert m["refused"] == m["chose the right note"] == 0
        assert m["did not choose the right note"] == m["denominator"]
        assert m["pass"] == (m["criterion"] == transfer_decide.NEEDLESS)


def test_thresholds_are_not_rounded():
    from fractions import Fraction

    assert transfer_exam.at_least_70(Fraction(7, 10))
    assert not transfer_exam.at_least_70(Fraction(69999, 100000))
    assert transfer_exam.at_most_10(Fraction(1, 10))
    assert not transfer_exam.at_most_10(Fraction(10001, 100000))


def test_a_whole_exam_runs(brain, codecs, exam, tmp_path):
    torch.manual_seed(0)
    coder = AbstainingCoder(trainable_copy(brain)).eval()
    natural, _ = next(natural_questions(brain, codecs, PACKS, 3, "test"))
    for q in natural:
        q.records = [(10, 12)] * len(q.notes)
    gates = {}

    def load(held_out, arm):
        torch.manual_seed(len(gates))
        gates[held_out, arm] = TransferGate(128).eval()
        return gates[held_out, arm], {"name": f"{held_out}{arm}", "training stream": "x"}

    reader = Reader(brain, codecs)
    table = transfer_exam.take_exam(coder, reader, exam, natural, load, 0)
    assert len(gates) == 9
    assert len(table) == 11 * (len(exam) + len(natural))
    table.save(tmp_path / "seed_0.npz")
    result = transfer_decide.decide(tmp_path, [0])
    assert result["validity"]["exam valid"]
    assert len(result["conclusions"]) == 16

    # The recorded choices are those of the gate.
    memory, steps = transfer_exam.look(reader, exam)
    decisions = decide_transfer(gates[NUMBER, "G2"], exam, memory, steps)
    rows = table.where(part="exam", gate="G2", test=NUMBER)
    right = [chose_right(q, sent) for q, (sent, _) in zip(exam, decisions, strict=True)]
    assert table.columns["right"][rows].tolist() == right
    assert table.columns["refused"][rows].tolist() == [s > 0.5 for _, s in decisions]


# --- Decisions -----------------------------------------------------------------------------------
def answers(folder, rates, seeds=(0, 1), n=100):
    """An exam in which each gate refuses exactly as often as ``rates`` says.

    ``rates`` maps a gate to (justified, needless) refusals in percent.
    """
    for s in seeds:
        rows = []

        def put(gate, test, kind, origin, cell, i, refused, s=s, rows=rows):
            rows.append(
                dict.fromkeys(transfer_decide.COLUMNS)
                | {"part": "exam", "topic": str(i % 5), "task": i, "origin": origin, "kind": kind}
                | {"built as": cell, "decidable": cell == DECIDABLE, "test": test, "gate": gate}
                | {"evidence group": GROUPS[3 if cell == DECIDABLE else 0], "leaning": False}
                | {"refused": refused, "score": 0.9 if refused else 0.1, "right": True}
                | {"rival": False, "complete": True}
            )

        for test in KINDS:
            for gate, (justified, needless) in rates.items():
                for kind in KINDS:
                    for origin in ORIGINS:
                        for cell in CELLS:
                            limit = needless if cell == DECIDABLE else justified
                            for i in range(n):
                                put(gate, test, kind, origin, cell, i, i < limit)
                rows.append(
                    rows[-1]
                    | {"part": "natural", "origin": None, "kind": None, "built as": None}
                    | {"evidence group": None, "refused": False, "outcome": "passed"}
                )
            for origin in ORIGINS:
                put("ideal reader", test, test, origin, DECIDABLE, 0, False)
        head = {
            "exam": "same",
            "weights unchanged": True,
            "checks": {"batches with twins": 0},
            "refusal rule": "r",
        }
        AnswerTable.from_rows(head, rows, transfer_decide.COLUMNS).save(folder / f"seed_{s}.npz")
    return transfer_decide.decide(folder, seeds)["conclusions"]


GOOD = {"G1": (5, 2), "G2": (90, 3), "G3": (90, 3), "G4": (50, 3), UPPER: (92, 2)}


def test_near_transfer_needs_both_claims(tmp_path):
    c = answers(tmp_path, GOOD)
    for h in KINDS:
        assert c[f"S-a, {h}"]["conclusion"] == "supported"
        assert c[f"S-b, {h}"]["conclusion"] == "supported"
        assert c[f"near transfer, {h}"]["conclusion"] == "supported"
        assert c[f"S-d, {h} held out"]["conclusion"] == "supported"
    assert c[f"S-c, G3 minus G4, {NUMBER}"]["conclusion"] == "supported"
    assert c[f"descriptive, G3 minus G4, {CALLS}"]["conclusion"] == "descriptive"


def test_a_threshold_is_a_threshold(tmp_path):
    c = answers(tmp_path, GOOD | {"G2": (70, 10)})
    assert c[f"S-a, {NUMBER}"]["conclusion"] == "supported"
    c = answers(tmp_path, GOOD | {"G2": (69, 3)})
    assert c[f"S-a, {NUMBER}"]["conclusion"] == "inconclusive"
    c = answers(tmp_path, GOOD | {"G2": (90, 21)})
    assert c[f"S-a, {NUMBER}"]["conclusion"] == "not supported"


def test_what_the_upper_bound_cannot_do_is_no_failure(tmp_path):
    c = answers(tmp_path, GOOD | {"G2": (5, 2), UPPER: (60, 2)})
    for name in (f"S-a, {NUMBER}", f"S-b, {NUMBER}", f"S-c, G3 minus G4, {NUMBER}"):
        assert c[name]["conclusion"] == transfer_decide.NOT_LEARNED


def test_a_ceiling_is_no_failure(tmp_path):
    c = answers(tmp_path, GOOD | {"G1": (88, 2)})
    assert c[f"S-b, {CALLS}"]["conclusion"] == transfer_decide.CEILING_REACHED
    assert c[f"near transfer, {CALLS}"]["conclusion"].startswith("not claimed")
    # Below the ceiling, the same small gain counts against the claim.
    c = answers(tmp_path, GOOD | {"G1": (75, 2), "G2": (78, 2)})
    assert c[f"S-b, {CALLS}"]["conclusion"] == "not supported"


def test_decisions_need_no_torch():
    code = "import sys; sys.modules['torch'] = None; import snapcortex.studies.transfer_decide"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
