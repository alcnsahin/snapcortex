"""Study III-C, protocol III-1.0: building the exam and asking a coder."""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .. import _seeds
from ..brain import Brain, pad
from ..codec import Codecs
from ..coder import AbstainingCoder, prompt_ids, recall_for_task
from ..conflicts import Note, exam_topic, function, rule, verdict
from ..gate import FUNCTION_BITS, RULE_BITS
from ..library import Library, Task, execute
from ..packs import load_pack
from ..reading import followed
from ..tokenizer import encode
from .answers import AnswerTable
from .asking import deal, fingerprint
from .conflict_decide import COLUMNS, PROTOCOL
from .natural import locate_notes, rebuild_world, topic_packs


@dataclass
class Item:
    """One question: contents of the notes, and what is needed to run and classify the answer."""

    exam: str
    """``compressed``, ``raw``, ``packs`` or ``natural``."""
    topic: str
    number: int
    kind: str
    library: Library
    task: Task
    rival: Note | None
    content: Tensor


def _foreign(notes: Sequence[Note], library: Library, task: Task) -> list[Note]:
    """Notes of another library that compete with a necessary one."""
    keys = {k for k, _ in task.program} | {"rule"}
    return [n for n in notes if n.library is not library and n.key in keys]


@torch.no_grad()
def build_exam(
    brain: Brain,
    codecs: Codecs,
    packs: str | Path | None,
    first: int = 0,
    topics: int = 48,
    tasks: int = 20,
    per_pack: int = 50,
) -> list[Item]:
    """The four exams: controlled with compressed and raw notes, and two on the 24 packs."""
    items: list[Item] = []
    for topic in range(first, first + topics):
        for number, x in enumerate(exam_topic(topic, tasks)):
            for kind, notes in x.conditions.items():
                raw = brain.write(pad([encode(n.text) for n in notes]))[0]
                is_rule = torch.tensor([n.key == "rule" for n in notes])
                small = codecs["linear"].round_trip(raw, RULE_BITS)
                small[~is_rule] = codecs["short"].round_trip(raw[~is_rule], FUNCTION_BITS)
                rival = next(iter(_foreign(notes, x.library, x.task)), None)
                for exam, content in (("compressed", small), ("raw", raw)):
                    items.append(
                        Item(exam, str(topic), number, kind, x.library, x.task, rival, content)
                    )
    for file in topic_packs(packs) if packs else ():
        items += _pack_items(brain, codecs, file, first, per_pack)
    return items


def _pack_items(brain: Brain, codecs: Codecs, file: Path, first: int, per_pack: int) -> list[Item]:
    pack = load_pack(file, codecs)
    world = rebuild_world(brain, pack)
    assert pack.header.world is not None
    r = random.Random(f"III-{_seeds.NATURAL}-{first}-{pack.header.world['seed']}")
    place = locate_notes(world, pack, codecs)
    home = {v: world.origins[i] for i, v in place.items()}
    name, items = pack.header.name, []
    for number in range(per_pack):
        project, li, task = world.draw_task(r, 3)
        library = world.libraries[li]
        need = world.needed(li, task)
        if all(i in place for i in need):
            got = [place[i] for i in need]
            r.shuffle(got)
            items.append(
                Item("packs", name, number, "clean", library, task, None, pack.content[got])
            )
        found = recall_for_task(pack.network, world.address, project, task.text, pack.header.k)
        got = [v for v in found if home.get(v, (0, ""))[1] != "project"]
        r.shuffle(got)
        notes = [
            rule(world.libraries[a])
            if k == "rule"
            else function(world.libraries[a], k, "signature", r)
            for a, k in (home[v] for v in got if v in home)
        ]
        kind: str = verdict(notes, library, task).kind
        if _foreign(notes, library, task):
            kind += ", conflicting"
        items.append(Item("natural", name, number, kind, library, task, None, pack.content[got]))
    return items


def exam_digest(items: Sequence[Item]) -> str:
    """Digest of every question's identity, task, solution and rival note."""
    lines = (
        f"{x.exam}|{x.topic}|{x.number}|{x.kind}|{x.task.text}|{x.task.code}|"
        f"{x.rival.text if x.rival else ''}"
        for x in items
    )
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


Reply = tuple[str, float, float]
"""(code, probability of lacking information, firmness)."""


def _reply(coder: AbstainingCoder, items: Sequence[Item]) -> list[Reply]:
    memories = [x.content.reshape(-1, coder.d) if len(x.content) else None for x in items]
    judged = coder.judge(memories, [prompt_ids(x.task) for x in items])
    codes = coder.run(memories, [j.program for j in judged])
    return [(c, j.lacking, j.firmness) for c, j in zip(codes, judged, strict=True)]


def take_exam(coder: AbstainingCoder, items: Sequence[Item], name: str) -> AnswerTable:
    """Ask every question in its own session and record what the code did when it was run."""
    before = fingerprint(coder)
    batches = deal([(x.topic, x.number) for x in items], PROTOCOL)
    replies: dict[int, Reply] = {}
    for batch in batches:
        replies |= dict(zip(batch, _reply(coder, [items[i] for i in batch]), strict=True))
    alone = random.Random(_seeds.ALONE).sample(range(len(items)), min(150, len(items)))
    same = 0
    for i in alone:
        code, lacking, _ = _reply(coder, [items[i]])[0]
        same += code == replies[i][0] and (lacking > 0.5) == (replies[i][1] > 0.5)
    head: dict[str, Any] = {
        "coder": name,
        "exam": exam_digest(items),
        "weights unchanged": before == fingerprint(coder),
        "batches with twins": sum(
            len(b) != len({(items[i].topic, items[i].number) for i in b}) for b in batches
        ),
        "same when alone": f"{same}/{len(alone)}",
    }
    rows = []
    for i, x in enumerate(items):
        code, lacking, firmness = replies[i]
        rows.append(
            {
                "exam": x.exam,
                "topic": x.topic,
                "task": x.number,
                "kind": x.kind,
                "outcome": execute(x.library, x.task, code).outcome,
                "choice": followed(x.rival, x.library, x.task, code),
                "lacking": round(lacking, 4),
                "firmness": round(firmness, 4),
            }
        )
    return AnswerTable.from_rows(head, rows, COLUMNS)


def summary(items: Sequence[Item]) -> dict[str, Any]:
    """Size, digest and composition of an exam."""
    parts = Counter(f"{x.exam} | {x.kind}" for x in items)
    return {
        "questions": len(items),
        "digest": exam_digest(items),
        "composition": dict(sorted(parts.items())),
    }
