import copy
import random
from collections import Counter, defaultdict

import pytest
import torch

from snapcortex import gate as G
from snapcortex import sources as S
from snapcortex.conflicts import verdict


@pytest.fixture(scope="module")
def topic():
    t = G.build_topic(0, "test", 5)
    for q in t.questions:  # what records usually look like
        bad = q.rival if q.kind.startswith("outdated") else -1
        q.records = [
            None if u is None else ((1 if j == bad else 11), 12) for j, u in enumerate(q.uses)
        ]
    return t


@pytest.fixture(scope="module")
def sourced():
    t = G.build_topic(1, "test", 4, blanks=False)
    for q in t.questions:
        bad = q.rival if q.kind.startswith("outdated") else -1
        q.records = [((1 if j == bad else 11), 12) for j, _ in enumerate(q.notes)]
    return t


def test_every_task_is_asked_in_seventeen_conditions(topic):
    kinds = Counter((q.kind, q.level) for q in topic.questions)
    assert len(kinds) == 17
    assert set(kinds.values()) == {5}


def test_the_notes_alone_never_settle_a_foreign_or_outdated_conflict(topic):
    for q in topic.questions:
        kind = verdict(q.notes, q.library, q.task).kind
        if q.kind.startswith(("foreign", "outdated")):
            assert kind == "ambiguous"
        else:
            assert kind == ("incomplete" if q.kind == "missing" else "unique")


def test_due_notes_are_enough(topic):
    for q in topic.questions:
        if q.kind != "missing":
            right = [q.notes[j] for j in q.right_notes()]
            assert verdict(right, q.library, q.task).kind == "unique"
            assert q.rival not in q.right_notes()


def test_twins_without_sources_hide_the_conflicting_pair(topic):
    for q in topic.questions:
        if q.level != "absent":
            continue
        pair = [q.rival, *(j for j in q.right_notes() if q.notes[j].key == q.notes[q.rival].key)]
        for j in pair:
            assert q.uses[j] is None
            assert q.tags[j] is None
            assert not q.links[j].any()


def test_labels_depend_on_what_a_gate_sees(topic):
    can = defaultdict(set)
    for q in topic.questions:
        for sees in ((), ("record",), ("links",), ("tag",)):
            can[G.group(q), sees].add(G.solvable(q, sees))
    assert can["foreign present", ()] == can["outdated present", ()] == {False}
    assert can["foreign present", ("links",)] == can["foreign present", ("tag",)] == {True}
    assert can["foreign present", ("record",)] == {False}
    assert can["outdated present", ("record",)] == {True}
    assert can["outdated present", ("links",)] == {False}
    assert all(v == {False} for (g, _), v in can.items() if g.endswith("absent"))


def inputs(questions, sees):
    torch.manual_seed(0)
    contents = [torch.randn(len(q.notes), 4, 128) for q in questions]
    steps = [torch.randn(len(q.task.program), 4, 128) for q in questions]
    return contents, steps, G.gate_inputs(questions, contents, steps, sees)


def test_hidden_sources_cannot_reach_a_gate(topic):
    """Changing a source that a gate must not see changes nothing in its input."""
    questions = topic.questions[:20]
    changed = copy.deepcopy(questions)
    for q in changed:
        q.tags, q.links = [0] * len(q.notes), 1 - q.links
        q.records = [(0, 12)] * len(q.notes)
    a, b = inputs(questions, ())[2], inputs(changed, ())[2]
    assert all(torch.equal(a[k], b[k]) for k in a if k != "due")
    seen = inputs(changed, ("links",))[2]
    assert not torch.equal(seen["links"], a["links"])
    assert not seen["source"].any()


@torch.no_grad()
def test_gate_ignores_order_and_padding(topic):
    torch.manual_seed(1)
    gate = G.Gate(128).eval()
    q = topic.questions[0]
    contents, steps, _ = inputs([q], ("record", "links"))
    alone = G.decide(gate, [q], contents, steps, ("record", "links"))[0]
    more = max(topic.questions, key=lambda x: len(x.notes))
    c2, s2, _ = inputs([more], ("record", "links"))
    beside = G.decide(gate, [q, more], contents + c2, steps + s2, ("record", "links"))[0]
    assert alone[0] == beside[0]
    assert alone[1] == pytest.approx(beside[1], abs=1e-5)

    order = list(range(len(q.notes)))
    random.Random(0).shuffle(order)
    p = copy.copy(q)
    p.notes = [q.notes[j] for j in order]
    p.records, p.tags = [q.records[j] for j in order], [q.tags[j] for j in order]
    p.links = q.links[order][:, order]
    p.due, p.rival = [order.index(j) if j >= 0 else -1 for j in q.due], -1
    moved = G.decide(gate, [p], [contents[0][order]], steps, ("record", "links"))[0]
    assert sorted(order[j] for j in moved[0]) == alone[0]
    assert moved[1] == pytest.approx(alone[1], abs=1e-5)


def test_loss_weights_the_two_decisions_the_same_for_every_share():
    pick, due = torch.zeros(4, 1, 2), torch.tensor([[[1.0, 0.0]]]).expand(4, 1, 2)
    scores = torch.zeros(4)
    half = G.gate_loss(pick, scores, due, torch.tensor([True, True, False, False]), 0.5)[1]
    quarter = G.gate_loss(pick, scores, due, torch.tensor([True, True, True, False]), 0.25)[1]
    assert half.item() == pytest.approx(quarter.item())


def test_largest_linked_group():
    links = torch.zeros(5, 5)
    for a, b in ((0, 1), (1, 2), (3, 4)):
        links[a, b] = links[b, a] = 1
    assert G.largest_cluster(links) == [0, 1, 2]


# --- Missing sources -----------------------------------------------------------------------------
def test_hiding_changes_only_what_is_known(sourced):
    q = sourced.questions[0]
    h = S.hide(q, [1], [2])
    assert h.notes is q.notes
    assert h.records[1] is None
    assert h.records[2] == q.records[2]
    assert not h.links[2].any()
    assert h.dark == [2]
    assert q.links[2].any() or not q.dark, "the original question is untouched"


def test_exam_covers_thirty_two_conditions(sourced):
    cells = Counter((q.kind, q.level, q.condition) for q in S.exam_variants(sourced.questions))
    assert len(cells) == 32
    assert set(cells.values()) == {4}
    assert S.exam_variants(sourced.questions)[5].dark == S.exam_variants(sourced.questions)[5].dark


def test_ideal_reader_uses_exactly_the_visible_sources(sourced):
    can = defaultdict(list)
    for q in S.exam_variants(sourced.questions):
        can[q.kind.split()[0], q.condition].append(S.ideal_reader(q)[0])
    assert all(can["clean", "none known"]), "without a conflict nothing needs a source"
    assert not any(can["missing", "complete"])
    assert not any(can["foreign", "neither"])
    assert not any(can["outdated", "neither"])
    assert all(can["outdated", "complete"])
    assert sum(can["foreign", "complete"]) >= 7


def test_beliefs_are_probabilities_and_favour_the_right_note(sourced):
    for q in sourced.questions:
        for b in S.beliefs(q):
            assert sum(b.probability) == pytest.approx(1)
            assert q.due[b.place] in b.candidates
            if q.kind.startswith("outdated"):
                best = b.candidates[b.probability.index(max(b.probability))]
                assert best == q.due[b.place]


def test_unknown_links_look_different_from_no_links(sourced):
    q = sourced.questions[0]
    n = len(q.notes)
    h = S.hide(q, [], [0])
    contents, steps = [torch.zeros(n, 4, 128)], [torch.zeros(3, 4, 128)]
    apart = S.masked_inputs([h], contents, steps, True)["links"][0, 0]
    before = S.masked_inputs([h], contents, steps, False)["links"][0, 0]
    assert not apart.any()
    assert before[:, 1].all(), "in III-A-1.0 an unknown link looked like no link"


def test_cluster_rule_keeps_notes_with_unknown_links(sourced):
    q = next(x for x in sourced.questions if x.kind == "foreign function")
    assert q.rival not in S.cluster_rule(q)
    assert q.rival in S.cluster_rule(S.hide(q, [], [q.rival]))
