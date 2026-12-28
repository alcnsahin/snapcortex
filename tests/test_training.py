"""One or two real steps of every training program: shapes fit, losses fall, targets are right."""

import copy
import random

import pytest
import torch

from snapcortex.coder import AbstainingCoder, trainable_copy
from snapcortex.library import execute
from snapcortex.signs import SignedCoder, Signs, learn_signs, topic_is_active
from snapcortex.training import brain as train_brain
from snapcortex.training import codec as train_codec
from snapcortex.training import coder as train_coder
from snapcortex.training import conflict as train_conflict
from snapcortex.training import gate as train_gate
from snapcortex.training.common import cosine
from snapcortex.worlds import build_world


def test_brain_training_moves_all_losses(tiny_brain):
    brain = copy.deepcopy(tiny_brain).train()
    b = next(iter(train_brain.Stream(6, 0)))
    optimiser = torch.optim.Adam(brain.parameters(), lr=1e-3)
    first = None
    for _ in range(4):
        loss = torch.stack(train_brain.losses(brain, b)).sum()
        first = first or loss.item()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
    assert loss.item() < first


def test_brain_samples_are_solvable():
    rng = random.Random(0)
    for easy in (0, 1, 3):
        s = train_brain.draw_sample(rng, easy)
        assert s.answer
        assert s.notes


def test_codec_training_step(tiny_brain, tiny_codecs):
    codec = copy.deepcopy(tiny_codecs["short"]).train()
    train_codec.tune(codec, tiny_brain, iter(train_brain.Stream(4, 1)), 2)
    changed = [
        k
        for k, v in codec.state_dict().items()
        if not torch.equal(v, tiny_codecs["short"].state_dict()[k])
    ]
    assert any(k.startswith("encoder") for k in changed)
    assert any(k.startswith("decoder") for k in changed)


def test_coder_training_leaves_the_note_writer_alone(tiny_brain, tiny_codecs):
    coder = train_coder.train(tiny_brain, tiny_codecs, steps=2, ramp=1, batch=4, workers=0)
    for block, old in zip(coder.brain.encoder, tiny_brain.encoder, strict=True):
        assert all(
            torch.equal(p, q) for p, q in zip(block.parameters(), old.parameters(), strict=True)
        )
    assert not all(
        torch.equal(p, q)
        for p, q in zip(
            coder.brain.decoder.parameters(), tiny_brain.decoder.parameters(), strict=True
        )
    )


def test_conflict_training_is_repeatable(tiny_brain, tiny_codecs):
    made = []
    for _ in range(2):
        torch.manual_seed(0)
        coder = AbstainingCoder(trainable_copy(tiny_brain))
        train_conflict.train(coder, tiny_brain, tiny_codecs, "C1", 0, steps=1)
        made.append(coder.state_dict())
    assert all(torch.equal(v, made[1][k]) for k, v in made[0].items())


@pytest.fixture(scope="module")
def gate_questions(tiny_brain, tiny_codecs):
    torch.manual_seed(0)
    coder = AbstainingCoder(trainable_copy(tiny_brain)).eval()
    return train_gate.make_questions(tiny_brain, tiny_codecs, coder, 0, [0])


@pytest.mark.parametrize("name", ["record+links", "notes+state", "record+links/rule", "E3"])
def test_gate_training_step(tiny_brain, tiny_codecs, gate_questions, name):
    gate = train_gate.train(
        name, tiny_brain, tiny_codecs, gate_questions, 0, steps=2, share_draws=50
    )
    assert all(p.isfinite().all() for p in gate.parameters())


def test_new_signs_teach_a_new_notation_without_touching_the_brain(brain, coder):
    """A short version of Study II: ``x >> f()`` never appears in training."""
    world, rng = build_world(brain, 3, 555, "pipe", 8), random.Random(0)

    def draw(n):
        out = []
        while len(out) < n:
            _, li, task = world.draw_task(rng, 1)
            memory = world.content[world.needed(li, task)].reshape(-1, 128)
            out.append((memory, world.libraries[li], task))
        return out

    examples, exam = draw(30), draw(40)
    before = {k: v.clone() for k, v in coder.state_dict().items()}
    signs = learn_signs(coder, examples, steps=100)

    def solved(plugged):
        codes = SignedCoder(coder, plugged).solve([m for m, *_ in exam], [t for *_, t in exam])
        return sum(execute(lib, t, c).passed for (_, lib, t), c in zip(exam, codes, strict=True))

    assert solved([]) == 0
    assert solved([signs]) >= 12
    assert all(torch.equal(v, before[k]) for k, v in coder.state_dict().items())


def test_signs_are_only_active_in_their_own_topic():
    assert topic_is_active([81, 82, 3], [80, 80], 1)
    assert not topic_is_active([1, 2, 83], [80, 80], 1)
    assert not topic_is_active([1, 81], [80, 80], 1)


def test_fresh_signs_change_no_spelling(coder):
    table = coder.brain.embedding.weight.clone()
    signed = SignedCoder(coder, [Signs(128)])
    with signed._new_spellings():
        assert torch.equal(coder.brain.embedding.weight, table)
    assert torch.equal(coder.brain.embedding.weight, table)


def test_learning_rate_rises_and_falls():
    rates = [cosine(1.0, s, 100, 10) for s in range(1, 101)]
    assert rates[0] < rates[9]
    assert max(rates) <= 1
    assert rates[-1] < 0.1
