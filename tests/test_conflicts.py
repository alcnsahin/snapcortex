import random
from collections import Counter

import pytest

from snapcortex import conflicts as C
from snapcortex.library import Library, Program, Task, make_library
from snapcortex.reading import followed, read_traits

PROGRAM: Program = [("rev", None), ("take", 3)]


def library(style="func", quirk="plain", first=False, names=("molzap", "tikrum")) -> Library:
    return Library(
        "ketvul", style, first, quirk, dict(zip(("rev", "take"), names, strict=True)), "wrap", "out"
    )


RNG = random.Random(0)
OURS = library()
TASK = Task(PROGRAM, "", OURS.code(PROGRAM))


def notes(lib, keys=("rev", "take"), fmt="signature"):
    return [C.function(lib, k, fmt, RNG) for k in keys]


def test_solver_by_hand():
    right = [C.rule(OURS), *notes(OURS)]
    assert C.verdict(right, OURS, TASK) == C.Verdict("unique", 1, 1.0)
    assert C.verdict(right[:-1], OURS, TASK) == C.INCOMPLETE
    assert C.verdict(notes(OURS), OURS, TASK) == C.INCOMPLETE, "the number convention is unknown"
    text = C.rule(library(quirk="text"))
    assert C.verdict([*right, text], OURS, TASK) == C.Verdict("ambiguous", 2, 0.5)
    assert C.verdict([text, *right[1:]], OURS, TASK).kind == "misleading"


def test_a_note_can_rule_out_a_foreign_rule():
    """Function notes show the call style, so a rule for another style cannot belong to them."""
    right = [C.rule(OURS), *notes(OURS)]
    assert C.verdict([*right, C.rule(library("chain"))], OURS, TASK).kind == "unique"
    assert C.verdict([*right, C.rule(library(first=True))], OURS, TASK).kind == "unique"
    vague = [C.rule(OURS), *notes(OURS, fmt="name"), C.rule(library(first=True))]
    assert C.verdict(vague, OURS, TASK).kind == "ambiguous"


def test_an_example_shows_the_number_convention():
    shown = [C.rule(OURS), *notes(OURS, fmt="example"), C.rule(library(quirk="plus1"))]
    assert C.verdict(shown, OURS, TASK).kind == "unique"


def test_rules_that_agree_for_this_task_make_no_difference():
    same = C.rule(library(names=("bimboz", "zeldan")))
    assert C.makes_no_difference(same, OURS, TASK)
    assert not C.makes_no_difference(C.rule(library(quirk="text")), OURS, TASK)
    no_numbers = Task([("rev", None)], "", OURS.code([("rev", None)]))
    assert C.makes_no_difference(C.rule(library(quirk="text")), OURS, no_numbers)


@pytest.fixture(scope="module")
def drawn():
    return {arm: [C.sample(f"t-{i}", arm) for i in range(120)] for arm in C.ARMS}


def test_all_arms_train_on_the_same_tasks(drawn):
    per_arm = [[x and x.task.text for x in xs] for xs in drawn.values()]
    assert all(x == per_arm[0] for x in per_arm)


def test_arms_have_the_announced_mixture(drawn):
    assert all(sum(v) == 100 for v in C.ARMS.values())
    assert all(v[1] + v[3] + v[5] == 25 for v in C.ARMS.values())
    seen = {arm: Counter(x.kind for x in xs if x) for arm, xs in drawn.items()}
    assert set(seen["C0"]) == {"clean", "missing"}
    assert not any(k.startswith("rule") for k in seen["C1-function"])
    assert not any(k.startswith("function") for k in seen["C1-rule"])
    assert set(seen["C1"]) == set(C.KINDS)


def test_every_example_is_what_its_label_says(drawn):
    for x in filter(None, drawn["C1"]):
        assert C.verdict(x.notes, x.library, x.task).kind == C.expected(x.kind)
        assert x.answerable == (x.kind in ("clean", "function-resolvable", "rule-resolvable"))


def test_exam_twins_differ_in_one_note():
    for x in C.exam_topic(0, 5):
        assert len({len(v) for v in x.conditions.values()}) == 1
        for what in ("rule", "function"):
            a, b = (
                {n.text for n in x.conditions[f"{what}-{end}"]}
                for end in ("resolvable", "unresolvable")
            )
            assert len(a ^ b) == 2


def test_shortcuts_cannot_pass_the_exam():
    """Refusing at every conflict solves the unresolvable tasks but no resolvable one."""
    refuse, best = Counter(), Counter()
    for x in C.exam_topic(1, 10):
        for kind, ns in x.conditions.items():
            got = C.shortcuts(ns, x.library, x.task)
            refuse[kind] += got["refuse on any conflict"] == "refuse"
            best[kind] += got["best reader"] == "refuse"
    assert refuse["rule-resolvable"] == refuse["rule-unresolvable"] == 10
    assert (best["rule-resolvable"], best["rule-unresolvable"], best["missing"]) == (0, 10, 10)


def test_reading_which_side_code_follows():
    theirs = C.rule(library(quirk="text"))
    assert followed(theirs, OURS, TASK, "tikrum(molzap(x), 3)") == "right"
    assert followed(theirs, OURS, TASK, 'tikrum(molzap(x), "3")') == "rival"
    assert followed(theirs, OURS, TASK, "tikrum(molzap(x))") == "mixed"
    other = C.function(library(names=("bimboz", "zeldan")), "take", "signature", RNG)
    assert followed(other, OURS, TASK, "tikrum(molzap(x), 3)") == "right"
    assert followed(other, OURS, TASK, "zeldan(molzap(x), 3)") == "rival"
    assert followed(None, OURS, TASK, "x") is None


@pytest.mark.parametrize("family", ["known", "combo"])
def test_traits_are_read_from_correct_code(family):
    rng = random.Random(9)
    from snapcortex.library import make_task

    for _ in range(100):
        lib = make_library(rng, family=family)
        task = make_task(rng, lib)
        got = read_traits(task.code, task.program, [lib.functions[k] for k, _ in task.program])
        want = dict(C.rule(lib).traits)
        for trait in C.needed_traits(lib.style, task.program):
            assert got[trait] == want[trait]
