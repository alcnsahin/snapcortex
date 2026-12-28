import random

import pytest

from snapcortex.library import QUIRKS, make_library, make_task, prompt
from snapcortex.notes import FORMATS, function_note, project_note, rule_note
from snapcortex.tokenizer import PAD, VOCABULARY, decode, encode


def test_vocabulary_is_fixed():
    """Weights depend on the order of the tokens."""
    assert len(VOCABULARY) == len(set(VOCABULARY)) == 186
    assert VOCABULARY[PAD] == "<pad>"


@pytest.mark.parametrize("family", ["known", "combo", "pipe"])
def test_everything_the_world_says_can_be_spelled(family):
    rng = random.Random(5)
    for _ in range(40):
        library = make_library(rng, "test", 10, family)
        texts = [rule_note(library), project_note(library.name, library)]
        texts += [function_note(library, k, f, rng) for k in library.functions for f in FORMATS]
        task = make_task(rng, library)
        for text in [*texts, prompt(task), task.code]:
            assert PAD not in encode(text)
        code = decode(encode(task.code))
        assert code.replace(" ", "") == task.code.replace(" ", "")


def test_function_notes_do_not_name_their_library():
    rng = random.Random(6)
    library = make_library(rng)
    for key in library.functions:
        assert library.name not in function_note(library, key, "signature", rng)


def test_rule_notes_tell_the_number_conventions_apart():
    rng, seen = random.Random(7), {}
    while len(seen) < len(QUIRKS):
        library = make_library(rng)
        seen[library.quirk] = rule_note(library).split(". ")[1]
    assert len(set(seen.values())) == len(QUIRKS)


def test_unknown_format_is_refused():
    rng = random.Random(0)
    library = make_library(rng)
    with pytest.raises(ValueError, match="format"):
        function_note(library, next(iter(library.functions)), "poem", rng)
