import random

import pytest

from snapcortex import library as lib
from snapcortex.library import HELD_OUT, OPERATIONS, PROBES, execute, make_library, make_task


def small(style: str, quirk: str = "plain", number_first: bool = False) -> lib.Library:
    names = {"rev": "molzap", "take": "tikrum"}
    assert set(names) <= set(OPERATIONS)
    return lib.Library("ketvul", style, number_first, quirk, names, "wrapon", "getout")


PROGRAM: lib.Program = [("rev", None), ("take", 3)]


@pytest.mark.parametrize(
    ("style", "quirk", "first", "code"),
    [
        ("func", "plain", False, "tikrum(molzap(x), 3)"),
        ("func", "plus1", True, "tikrum(4, molzap(x))"),
        ("func", "text", False, 'tikrum(molzap(x), "3")'),
        ("chain", "plain", False, "wrapon(x).molzap().tikrum(3).getout()"),
        ("pipe", "plus1", False, "x >> molzap() >> tikrum(4)"),
    ],
)
def test_every_style_writes_and_runs_its_own_code(style, quirk, first, code):
    library = small(style, quirk, first)
    task = lib.Task(PROGRAM, "", library.code(PROGRAM))
    assert task.code == code
    assert execute(library, task, code).passed


def test_errors_are_told_apart():
    library = small("func", "text")
    task = lib.Task(PROGRAM, "", library.code(PROGRAM))
    outcome = {c: execute(library, task, c).outcome for c in ("tikrum(molzap(x),", "nope(x)")}
    assert outcome == {"tikrum(molzap(x),": "syntax", "nope(x)": "name"}
    assert execute(library, task, "tikrum(molzap(x), 3)").outcome == "call"  # wants text
    silent = execute(library, task, 'tikrum(x, "3")')
    assert silent.outcome == "wrong"
    assert not silent.passed


@pytest.mark.parametrize(
    "code",
    [
        "__import__('os').getcwd()",
        "x.__class__",
        "(lambda: x)()",
        "[y for y in x]",
        "x if x else x",
        "open('a')",
    ],
)
def test_only_a_small_grammar_runs(code):
    library = small("func")
    assert not execute(library, lib.Task(PROGRAM, "", ""), code).passed


@pytest.mark.filterwarnings("error")
def test_odd_answers_fail_without_warnings():
    library = small("func")
    for code in ("3(x)", "8x", "tikrum(2(x), 3)"):
        assert not execute(library, lib.Task(PROGRAM, "", ""), code).passed


@pytest.mark.parametrize("family", ["known", "combo", "pipe"])
def test_generated_tasks_are_solved_by_their_own_solution(family):
    rng = random.Random(3)
    for _ in range(60):
        library = make_library(rng, "test", 12, family)
        task = make_task(rng, library)
        assert execute(library, task, task.code).passed
        assert len(lib.cues(task.text)) == len(task.program)


def test_held_out_combination_never_appears_in_training():
    rng = random.Random(0)
    seen = {(x.style, x.number_first, x.quirk) for x in (make_library(rng) for _ in range(400))}
    assert HELD_OUT not in seen
    assert all(style != "pipe" for style, *_ in seen)


def test_training_and_exam_names_never_meet():
    rng = random.Random(1)
    train = {n for _ in range(200) for n in make_library(rng, "train").functions.values()}
    test = {n for _ in range(200) for n in make_library(rng, "test").functions.values()}
    assert not train & test
    assert all(map(lib.is_test_name, test))
    assert not any(map(lib.is_test_name, train))


def test_unknown_family_is_refused():
    with pytest.raises(ValueError, match="family"):
        make_library(random.Random(0), family="other")


def test_probes_do_not_change():
    """Recorded outcomes depend on these inputs."""
    assert len(PROBES) == 6
    assert PROBES[0] == lib._probe_inputs()[0]
