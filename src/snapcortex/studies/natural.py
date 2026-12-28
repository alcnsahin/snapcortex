"""Questions whose notes come from the network inside a real pack instead of being set up."""

from __future__ import annotations

import random
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

from .. import _seeds
from ..brain import Brain
from ..codec import Codecs
from ..coder import AbstainingCoder, recall_for_task
from ..compression import Draft
from ..conflicts import function, rule, verdict
from ..gate import USES, Question, Record, RecordKey, _count, _wanted, answer
from ..library import Library, execute, make_task
from ..packs import SUFFIX, Pack, load_pack
from ..worlds import Origin, World, build_world


def topic_packs(folder: str | Path) -> list[Path]:
    """The 24 packs of Study I, in order."""
    return sorted(Path(folder).glob(f"topic-*{SUFFIX}"))


def rebuild_world(brain: Brain, pack: Pack) -> World:
    """The invented libraries a pack was made from, so that written code can be run."""
    info = pack.header.world
    if info is None:
        raise ValueError(f"{pack.header.name} does not say which world it was made from")
    return build_world(brain, info["libraries"], info["seed"], info.get("family", "known"))


@torch.no_grad()
def locate_notes(world: World, pack: Pack, codecs: Codecs) -> dict[int, int]:
    """World note -> its place in the pack, found by storing each note the way the pack does."""
    draft = Draft(world, codecs)
    draft.set_levels(**pack.header.content)
    distance = torch.cdist(draft.open()[0].flatten(1), pack.content.flatten(1))
    nearest, place = distance.min(1)
    # A note that was dropped is at least ten times farther from its nearest neighbour.
    return {i: int(j) for i, (d, j) in enumerate(zip(nearest, place, strict=True)) if d < 5}


@dataclass
class PackTopic:
    """What is needed to earn records for the notes in a pack."""

    name: str
    libraries: list[Library]
    place: dict[Origin, int]
    content: Tensor


def natural_questions(
    brain: Brain, codecs: Codecs, folder: str | Path, per_pack: int, stream: str
) -> Iterator[tuple[list[Question], PackTopic]]:
    """Gate questions from every pack: the network recalls, the project note is left out."""
    for file in topic_packs(folder):
        pack = load_pack(file, codecs)
        world = rebuild_world(brain, pack)
        assert pack.header.world is not None
        r = random.Random(f"III-A-{stream}-{pack.header.world['seed']}")
        home = {v: world.origins[i] for i, v in locate_notes(world, pack, codecs).items()}
        place = {origin: v for v, origin in home.items()}
        net = pack.network
        near = {
            v: {
                int(j)
                for j, w in zip(net.neighbours[v], net.weights[v], strict=True)
                if j >= 0 and w > 0
            }
            for v in home
        }
        questions = []
        for number in range(per_pack):
            project, li, task = world.draw_task(r, 3)
            library = world.libraries[li]
            found = recall_for_task(net, world.address, project, task.text, pack.header.k)
            got = [v for v in found if v in home and home[v][1] != "project"]
            r.shuffle(got)
            notes = [
                rule(world.libraries[a])
                if k == "rule"
                else function(world.libraries[a], k, "signature", r)
                for a, k in (home[v] for v in got)
            ]
            wanted = [place.get((li, k)) for k in [k for k, _ in task.program] + ["rule"]]
            due = [got.index(v) if v is not None and v in got else -1 for v in wanted]
            links = torch.tensor(
                [[float(a != b and (b in near[a] or a in near[b])) for b in got] for a in got]
            ).reshape(len(got), len(got))
            own = [n for n in notes if n.library is library]
            questions.append(
                Question(
                    topic=pack.header.name,
                    number=number,
                    kind="natural",
                    level=None,
                    library=library,
                    task=task,
                    notes=notes,
                    due=due,
                    rival=-1,
                    tags=[int(home[v][0] == li) for v in got],
                    links=links,
                    uses=[(pack.header.name, *home[v]) for v in got],
                    content=pack.content[got],
                    complete=verdict(own, library, task).kind == "unique",
                )
            )
        yield questions, PackTopic(pack.header.name, world.libraries, place, pack.content)


def earn_pack_records(
    coder: AbstainingCoder, topic: PackTopic, stream: str
) -> dict[RecordKey, Record]:
    """Use every note of a pack in 12 real tasks, exactly as the pack stores it."""
    name = _seeds.topic(topic.name)
    r = random.Random(f"III-A-{_seeds.PACK_HISTORY}-{stream}-{name}")
    jobs = []
    for li, library in enumerate(topic.libraries):
        have = [k for k in library.functions if (li, k) in topic.place]
        has_rule = (li, "rule") in topic.place
        left = dict.fromkeys(have, USES) | ({"rule": USES} if has_rule else {})
        for _ in range(4000):
            if not any(left.values()):
                break
            task = make_task(r, library, 3)
            if any(k not in have for k, _ in task.program):
                continue
            hit = _wanted(left, task)
            for k in hit:
                left[k] -= 1
            if hit:
                shown = [topic.place[li, k] for k, _ in task.program]
                shown += [topic.place[li, "rule"]] if has_rule else []
                keys: list[RecordKey] = [(topic.name, li, k) for k in hit]
                jobs.append((library, task, keys, r.sample(shown, len(shown))))
    answers = answer(coder, [topic.content[s] for *_, s in jobs], [t for _, t, *_ in jobs])
    records: dict[RecordKey, Record] = {}
    for (library, task, keys, _), (code, _) in zip(jobs, answers, strict=True):
        _count(records, keys, execute(library, task, code).passed)
    return records
