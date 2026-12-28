import random

import pytest
import torch

from snapcortex.brain import pad, stack_memories
from snapcortex.coder import (
    AbstainingCoder,
    SymbolicCoder,
    prompt_ids,
    recall_for_task,
    trainable_copy,
)
from snapcortex.library import make_library, make_task
from snapcortex.tokenizer import BOS, encode
from snapcortex.weights import load_abstaining, load_codec, load_coder, save_weights
from snapcortex.worlds import build_world, passes, solve_in_text


@torch.no_grad()
def test_notes_become_vectors_and_unit_addresses(tiny_brain):
    content, address = tiny_brain.write(pad([encode("project bimzel uses library tikmol")] * 2))
    assert content.shape == (2, 4, 128)
    assert torch.allclose(address.norm(dim=-1), torch.ones(2))


@torch.no_grad()
def test_padding_changes_nothing(tiny_brain):
    ids = encode("project bimzel uses library tikmol")
    alone = tiny_brain.write(pad([ids]))[0]
    beside = tiny_brain.write(pad([ids, ids * 3]))[0][:1]
    assert torch.allclose(alone, beside, atol=1e-5)


@torch.no_grad()
def test_generation_agrees_with_one_long_look(tiny_brain):
    """Decoding with a cache gives the same tokens as recomputing everything."""
    torch.manual_seed(2)
    memory, ids = torch.randn(8, 128), [BOS, 20, 21]
    got = tiny_brain.generate([memory], [ids], stop=-1, max_new=6)[0]
    for _ in range(6):
        ids.append(int(tiny_brain.think(memory[None], torch.tensor([ids]))[0, -1].argmax()))
    assert got == ids[3:]


@torch.no_grad()
def test_gaps_in_memory_are_ignored(tiny_brain):
    torch.manual_seed(3)
    a, ids = torch.randn(4, 128), torch.tensor([[BOS, 20, 21]])
    memory, keep = stack_memories([a, torch.randn(12, 128)], 128)
    assert torch.allclose(
        tiny_brain.think(memory[:1], ids, keep=keep[:1]), tiny_brain.think(a[None], ids), atol=1e-4
    )


@torch.no_grad()
def test_codes_are_signs_and_any_length_can_be_read(tiny_codecs):
    content = torch.randn(3, 4, 128)
    for codec in tiny_codecs.values():
        for m in codec.sizes:
            code = codec.encode(content, m)
            assert set(code[:, :m].unique().tolist()) <= {-1.0, 1.0}
            assert not code[:, m:].any()
            back, address = codec.decode(code)
            assert back.shape == content.shape
            assert torch.allclose(address.norm(dim=-1), torch.ones(3), atol=1e-5)


def test_batches_do_not_change_a_symbolic_program(coder, brain):
    rng = random.Random(4)
    tasks, memories = [], []
    for _ in range(12):
        world = build_world(brain, 1, rng.randrange(10**6), n_functions=6)
        _, li, task = world.draw_task(rng, rng.randint(1, 5))
        tasks.append(task)
        memories.append(world.content[world.needed(li, task)].reshape(-1, 128))
    together = coder.solve(memories, tasks)
    assert together == [coder.solve([m], [t])[0] for m, t in zip(memories, tasks, strict=True)]


def test_published_coder_solves_unseen_libraries(coder, brain):
    """With the correct notes nearly every two-step task is solved; without notes none is."""
    rng = random.Random(5)
    world = build_world(brain, 6, 909)
    drawn = [world.draw_task(rng, 2) for _ in range(60)]
    memories = [world.content[world.needed(li, t)].reshape(-1, 128) for _, li, t in drawn]
    tasks = [t for *_, t in drawn]

    def score(codes):
        return sum(
            passes(world.libraries[li], t, c) for (_, li, t), c in zip(drawn, codes, strict=True)
        )

    assert score(coder.solve(memories, tasks)) >= 50
    assert score(coder.solve([None] * 60, tasks)) == 0
    assert score(solve_in_text(brain, memories, tasks)) >= 50


def test_the_network_brings_back_the_right_notes(brain):
    rng = random.Random(6)
    world = build_world(brain, 6, 910)
    hit = 0
    for _ in range(40):
        project, li, task = world.draw_task(rng, 2)
        found = recall_for_task(world.network, world.address, project, task.text, 8)
        hit += set(world.needed(li, task)) <= set(found)
    assert hit >= 20


def test_worlds_are_reproducible(tiny_brain):
    a, b = build_world(tiny_brain, 3, 11), build_world(tiny_brain, 3, 11)
    assert a.texts == b.texts
    assert a.projects == b.projects
    assert torch.equal(a.content, b.content)
    assert a.texts != build_world(tiny_brain, 3, 12).texts


@torch.no_grad()
def test_abstaining_coder_reports_a_probability(tiny_brain):
    rng = random.Random(7)
    coder = AbstainingCoder(trainable_copy(tiny_brain)).eval()
    library = make_library(rng)
    tasks = [make_task(rng, library) for _ in range(3)]
    judged = coder.judge(
        [None, torch.randn(4, 128), torch.randn(8, 128)], list(map(prompt_ids, tasks))
    )
    assert all(0 <= j.lacking <= 1 for j in judged)
    assert all(1 <= len(j.program) <= 8 for j in judged)


def test_weights_survive_saving(tmp_path, tiny_brain):
    coder = SymbolicCoder(trainable_copy(tiny_brain)).eval()
    file = tmp_path / "coder.safetensors"
    save_weights(coder, file, "coder", {"bits": 16})
    again = load_coder(file, tiny_brain)
    assert all(torch.equal(v, again.state_dict()[k]) for k, v in coder.state_dict().items())
    assert load_abstaining(file, tiny_brain).bits == 16
    with pytest.raises(ValueError, match="expected codec"):
        load_codec(file)
