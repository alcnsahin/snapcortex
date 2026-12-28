import json
import random
import shutil
from dataclasses import asdict

import numpy as np
import pytest
import torch

from conftest import PACKS
from snapcortex.coder import recall_for_task
from snapcortex.compression import (
    ADDRESS_LEVELS,
    CONTENT_LEVELS,
    Compressor,
    Draft,
    parse_level,
    quantise,
)
from snapcortex.packs import (
    MAGIC,
    PackError,
    PackHeader,
    find_problems,
    load_pack,
    plug,
    read_header,
    save_pack,
    write_pack_file,
)
from snapcortex.signs import Signs
from snapcortex.studies.natural import locate_notes, rebuild_world, topic_packs
from snapcortex.worlds import build_world, passes


@pytest.fixture(scope="module")
def draft(tiny_brain, tiny_codecs):
    return Draft(build_world(tiny_brain, 3, 21), tiny_codecs)


@pytest.mark.parametrize("bits", [1, 2, 4, 8, 16])
def test_rounding_is_stable_and_gets_finer(bits):
    x = torch.randn(50, 64)
    once = quantise(x, bits)
    assert torch.allclose(quantise(once, bits), once, atol=1e-3 if bits == 16 else 1e-5)
    assert len(once[0].unique()) <= 2**bits
    if 1 < bits < 16:
        assert (once - x).abs().max() <= x.abs().max() / (2 ** (bits - 1) - 0.5)


@pytest.mark.parametrize("content", ["raw16", "raw8", "raw4", "linear256", "short64"])
@pytest.mark.parametrize("address", ["raw16", "raw4", "raw1", "code"])
def test_a_pack_opens_to_what_the_draft_promised(tmp_path, draft, tiny_codecs, content, address):
    d = draft.clone()
    d.set_levels(address, rule=content, function=content, project=content)
    file = tmp_path / "topic.scx"
    if address == "code" and content.startswith("raw"):
        pytest.skip("an address can only be recovered from a code")
    size = save_pack(d, file, "topic", version=1)
    pack = load_pack(file, tiny_codecs)
    vectors, network = d.open()
    order = sorted(
        range(len(d.kinds)), key=lambda i: ("rule", "function", "project").index(d.kinds[i])
    )
    assert torch.allclose(pack.content, vectors[order], atol=2e-2)
    assert np.allclose(pack.network.keys[: pack.header.notes], network.keys[order], atol=2e-2)
    assert pack.header.links == len(d.links)
    assert pack.header.info == {"version": 1}
    body = len(read_header(file)[1])
    assert body < size == file.stat().st_size
    # The study's own measure counts one byte per link; the file stores both ends.
    assert body == pytest.approx(d.size()["total"] + len(d.links), abs=3)


def test_dropped_notes_do_not_reach_the_file(tmp_path, draft, tiny_codecs):
    d = draft.clone()
    d.keep[:5] = False
    save_pack(d, tmp_path / "a.scx", "a")
    pack = load_pack(tmp_path / "a.scx", tiny_codecs)
    assert pack.header.notes == len(d.kinds) - 5
    assert pack.header.links < len(d.links)


def test_signs_travel_in_the_pack(tmp_path, draft, tiny_codecs):
    signs = Signs(128, 4, [7, 9])
    signs.outputs.data = torch.randn(2, 128)
    signs.quantise(4)
    save_pack(draft, tmp_path / "a.scx", "a", signs)
    got = load_pack(tmp_path / "a.scx", tiny_codecs).signs
    assert got is not None
    assert got.output_ids == [7, 9]
    assert torch.allclose(got.vectors, signs.vectors, atol=1e-3)
    assert torch.allclose(got.outputs, signs.outputs, atol=1e-3)


def test_every_changed_byte_of_knowledge_is_noticed(tmp_path):
    source = PACKS / "topic-35.scx"
    data = source.read_bytes()
    start = len(data) - len(read_header(source)[1])
    for at in (start, start + 777, len(data) - 1):
        broken = bytearray(data)
        broken[at] ^= 1
        (tmp_path / "x.scx").write_bytes(broken)
        with pytest.raises(PackError, match="damaged"):
            read_header(tmp_path / "x.scx")


def test_files_that_are_not_packs_are_refused(tmp_path):
    file = tmp_path / "x.scx"
    for data in (b"", b"hello", MAGIC, MAGIC + b"\x05\x00\x00\x00{}{}{", b"PK" + bytes(50)):
        file.write_bytes(data)
        with pytest.raises(PackError):
            read_header(file)


def test_short_bodies_and_links_to_nowhere_are_refused(tmp_path, codecs):
    header, body = read_header(PACKS / "topic-35.scx")
    file = tmp_path / "x.scx"
    write_pack_file(file, PackHeader(**asdict(header)), body[:-600])
    with pytest.raises(PackError, match="shorter"):
        load_pack(file, codecs)
    # The links of this pack are its last bytes; aim one at note 255 of 80.
    bad = bytearray(body)
    bad[-1] = 255
    write_pack_file(file, PackHeader(**asdict(header)), bytes(bad))
    with pytest.raises(PackError, match="does not exist"):
        load_pack(file, codecs)
    assert load_pack(file, codecs, check=False).header.notes == 80


def test_published_packs_hold_no_readable_knowledge(brain):
    for file in topic_packs(PACKS):
        header, body = read_header(file)
        assert header.name in json.dumps(asdict(header))
        for name in ("rev", "library", "sort"):
            assert name.encode() not in body


def test_published_packs_are_sound(brain, codecs):
    files = topic_packs(PACKS)
    assert len(files) == 24
    for file in (files[0], files[-1]):
        pack = load_pack(file, codecs)
        unreadable = [p for p in find_problems(pack, brain) if "cannot be read" in p]
        assert len(unreadable) <= 0.1 * pack.header.notes


def test_a_published_pack_answers_in_a_fresh_session(brain, coder, codecs):
    """Only the file is used to answer; the world is rebuilt to ask and to run the code."""
    pack = load_pack(PACKS / "topic-35.scx", codecs)
    world = rebuild_world(brain, pack)
    rng = random.Random(1)
    drawn = [world.draw_task(rng, 2) for _ in range(40)]

    def score(net, content):
        found = [recall_for_task(net, world.address, p, t.text, pack.header.k) for p, _, t in drawn]
        codes = coder.solve([content[x].reshape(-1, 128) for x in found], [t for *_, t in drawn])
        return sum(
            passes(world.libraries[li], t, c) for (_, li, t), c in zip(drawn, codes, strict=True)
        )

    assert score(pack.network, pack.content) >= 28
    other = load_pack(PACKS / "topic-20.scx", codecs)
    assert score(other.network, other.content) == 0


def test_plugging_keeps_packs_apart(codecs):
    a, b = (load_pack(PACKS / f"topic-{n}.scx", codecs) for n in ("34", "35"))
    content, net = plug([a, b])
    n = a.header.notes
    assert len(content) == len(net) == n + b.header.notes
    first, second = net.neighbours[:n], net.neighbours[n : len(net)]
    assert first.max() < n
    assert second[second >= 0].min() >= n
    assert plug([a])[1] is a.network
    with pytest.raises(ValueError, match="no packs"):
        plug([])


def test_notes_of_a_pack_are_found_again(brain, codecs):
    pack = load_pack(PACKS / "topic-35.scx", codecs)
    world = rebuild_world(brain, pack)
    place = locate_notes(world, pack, codecs)
    assert sorted(place.values()) == list(range(pack.header.notes))


def test_levels_are_ordered_from_large_to_small(draft):
    sizes = []
    for level in CONTENT_LEVELS:
        d = draft.clone()
        d.set_levels(rule=level, function=level, project=level)
        sizes.append(d.size()["content"])
    assert sizes == sorted(sizes, reverse=True)
    assert parse_level("linear256") == ("linear", 256)
    assert ADDRESS_LEVELS[-1] == "code"


def test_careful_compression_shrinks_without_hurting(brain, codecs):
    world = build_world(brain, 2, 31, n_functions=6)
    rng = random.Random(0)
    questions = iter(lambda: world.draw_task(rng), None)
    d = Draft(world, codecs)
    c = Compressor(d, questions, probe=16)
    exam = [world.draw_task(rng) for _ in range(40)]
    before = sum(c.attempt(d, exam)[0])
    for _ in range(8):
        c.trial()
    assert c.draft.size()["total"] < d.size()["total"]
    assert sum(c.attempt(c.draft, exam)[0]) >= before - 4
    assert any(t.kept for t in c.log)
    assert c.experience().levels


def test_copying_a_pack_changes_nothing(tmp_path, codecs):
    shutil.copy(PACKS / "new-pipe-0.scx", tmp_path / "x.scx")
    pack = load_pack(tmp_path / "x.scx", codecs)
    assert pack.signs is not None
    assert pack.header.signs == {"vectors": 4, "outputs": pack.signs.output_ids, "d": 128}
