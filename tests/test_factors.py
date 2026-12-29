"""Study III-A-3: decisions that were fixed before the results."""

import subprocess
import sys
from itertools import product

import pytest

from snapcortex._factor_names import (
    BOTH,
    FORM_ONLY,
    KIND_ONLY,
    OLD_FAILURE,
    OLD_FORM_ONLY,
    TRANSITIONS,
)
from snapcortex._transfer_names import UPPER
from snapcortex.studies import factors_decide as fd
from snapcortex.studies.factors_decide import FAILED, PASSED, UNCLEAR
from snapcortex.studies.transfer_decide import CHOICE, NEEDLESS


def verdict(value, home=95, top=75, base=0):
    """The conclusion if every measure is known: the gate refuses ``value`` percent where it
    should, away from the setting it was trained in, and ``home`` percent there."""

    def measure(gate, seed, setting, origin, state, what):
        if what == NEEDLESS:
            return 2
        if what == CHOICE:
            return 90
        if gate in (UPPER, "control"):
            return top if gate == UPPER else base
        return home if gate == setting else value

    return fd.judge(measure, [0, 1, 2, 3], "N-func", "N-chain")["conclusion"]


def test_thresholds_of_a_transition():
    assert verdict(70) == PASSED
    assert verdict(69.999) == UNCLEAR
    assert verdict(30) == UNCLEAR
    assert verdict(29.999) == FAILED


def test_transitions_without_a_conclusion_are_no_failures():
    assert verdict(5, home=60) == fd.NOT_AT_HOME
    assert verdict(5, top=69.9) == fd.NOT_LEARNED
    assert verdict(95, base=85) == fd.AT_CEILING
    assert verdict(75, base=60) == UNCLEAR


def test_one_bad_seed_is_enough_to_miss():
    def measure(gate, seed, setting, origin, state, what):
        if what == NEEDLESS:
            return 2
        return 0 if gate == "control" else 60 if (gate, seed) == ("N-func", 3) else 90

    found = fd.judge(measure, [0, 1, 2, 3], "N-func", "N-chain")
    assert found["conclusion"] == fd.NOT_AT_HOME
    assert found["cells without a conclusion"] == []


def test_every_sentence_that_clears_the_form_carries_its_limit():
    groups = (FORM_ONLY, KIND_ONLY, BOTH, OLD_FAILURE, OLD_FORM_ONLY)
    assert {x for g in groups for x in g} == set(TRANSITIONS)
    seen = set()
    for pick in product((PASSED, FAILED, UNCLEAR), repeat=len(groups)):
        got = fd.explain({x: c for g, c in zip(groups, pick, strict=True) for x in g})
        form, _, _, old, old_form = pick
        kind = pick[1]
        seen.add(got["2x2"])
        for k in ("form only", "both"):
            assert not got[k].startswith(fd.HARMLESS) or fd.LIMIT in got[k]
        if form == PASSED and got["2x2"] != fd.OPEN:
            assert fd.LIMIT in got["2x2"]
        if (old, old_form) == (FAILED, PASSED) and got["bridge"] != fd.OPEN:
            assert fd.LIMIT_OLD in got["bridge"]
        assert (got["bridge"] == fd.BRIDGE_FORM) == (
            (old, old_form, kind) == (FAILED, FAILED, PASSED)
        )
        assert got["bridge: old failure reproduced"] == (old == FAILED)
    assert seen == {*fd.PATTERNS.values(), fd.OPEN}


@pytest.mark.parametrize("odd", FORM_ONLY)
def test_one_deviating_direction_leaves_the_cause_open(odd):
    found = dict.fromkeys(TRANSITIONS, FAILED) | dict.fromkeys(FORM_ONLY, PASSED)
    assert fd.explain(found)["2x2"].startswith("Here, the change of kind")
    assert fd.explain(found | {odd: UNCLEAR})["2x2"] == fd.OPEN


def test_decisions_need_no_torch():
    code = "import sys; sys.modules['torch'] = None; import snapcortex.studies.factors_decide"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
