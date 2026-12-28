"""Squeezing a topic into few bytes without losing what it is good for.

A :class:`Draft` is a topic at full size together with the choices for storing it: how each kind of
note, the addresses and the links are written. :class:`Compressor` looks for good choices by itself.
It tries a change, solves fresh tasks with the result, and undoes the change if fewer programs work.
What it learns about its own methods can be carried to the next topic.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal, NamedTuple

import numpy as np
import torch
from torch import Tensor

from .codec import Codecs
from .library import Task, cues
from .network import AssociativeNetwork, FloatArray
from .worlds import World, passes, solve_in_text, world_network_config

CONTENT_LEVELS = (
    "raw16",
    "raw8",
    "raw4",
    "linear384",
    "linear256",
    "linear192",
    "linear128",
    "short64",
    "short48",
    "short40",
    "short32",
    "short24",
    "short16",
)
"""How a note's content can be stored, longest first: numbers of n bits, or a code of n bits."""

ADDRESS_LEVELS = ("raw16", "raw8", "raw4", "raw2", "raw1", "code")
"""How addresses can be stored; ``code`` means they are recovered from the content code."""

KINDS = ("rule", "function", "project")
METHODS = (
    "content:rule",
    "content:function",
    "content:project",
    "address",
    "thin links",
    "hub links",
    "drop weights",
    "drop notes",
    "recall settings",
)
TOPIC_DEGREE = 80
"""Links per node when a stored topic is opened; every link of a topic must fit."""

Question = tuple[str, int, Task]
"""(project, library number, task)."""


def quantise(x: Tensor, bits: int) -> Tensor:
    """Round every row to ``bits``-bit numbers relative to its own largest value."""
    if bits == 16:
        return x.half().float()
    if bits == 1:
        ones: Tensor = x.sign() * x.abs().mean(-1, keepdim=True)
        return ones
    top, n = x.abs().amax(-1, keepdim=True).clamp_min(1e-9), 2 ** (bits - 1) - 0.5
    return ((x / top * n - 0.5).round().clamp(-n - 0.5, n - 0.5) + 0.5) / n * top


def parse_level(level: str) -> tuple[str, int]:
    """``linear256`` -> ``("linear", 256)``."""
    name = level.rstrip("0123456789")
    return name, int(level[len(name) :])


class Draft:
    """A topic and the way it will be stored. All topics share the brain and the alphabets."""

    def __init__(self, world: World, codecs: Codecs | None = None) -> None:
        self.world, self.codecs = world, codecs
        self.kinds = [k if k in ("rule", "project") else "function" for _, k in world.origins]
        self.content = dict.fromkeys(KINDS, 0)
        """Index into :data:`CONTENT_LEVELS` for each kind of note."""
        self.address = 0
        """Index into :data:`ADDRESS_LEVELS`."""
        self.weighted = True
        self.k, self.hops, self.direct = 6, 5, world_network_config().direct
        self.keep = np.ones(len(world.texts), bool)
        self.links: dict[tuple[int, int], float] = {}
        net = world.network
        for i in range(len(world.texts)):
            for j, w in zip(net.neighbours[i], net.weights[i], strict=True):
                if j >= 0 and w > 0:
                    pair = (min(i, int(j)), max(i, int(j)))
                    self.links[pair] = max(self.links.get(pair, 0.0), float(w))

    def clone(self) -> Draft:
        """An independent copy that shares the topic itself."""
        d = copy.copy(self)
        d.content, d.keep, d.links = dict(self.content), self.keep.copy(), dict(self.links)
        return d

    def set_levels(self, address: str | None = None, **content: str) -> None:
        """Choose levels by name, for example ``set_levels(rule="linear384", address="raw1")``."""
        for kind, level in content.items():
            self.content[kind] = CONTENT_LEVELS.index(level)
        if address is not None:
            self.address = ADDRESS_LEVELS.index(address)

    def size(self) -> dict[str, float]:
        """Bytes for content, addresses and links, the measure Study I compressed by.

        It counts one index byte per link and no header. A pack file stores both ends of a link,
        so it is ``len(links)`` bytes plus a header of about 250 bytes larger than this.
        """
        _, slots, d = self.world.content.shape
        content = address = 0.0
        for i in np.nonzero(self.keep)[0]:
            how, m = parse_level(CONTENT_LEVELS[self.content[self.kinds[i]]])
            content += slots * d * m / 8 + (0 if m == 16 else 2 * slots) if how == "raw" else m / 8
            level = ADDRESS_LEVELS[self.address]
            if level != "code":
                address += 64 * int(level[3:]) / 8 + (0 if level == "raw16" else 2)
        live = sum(bool(self.keep[i] and self.keep[j]) for i, j in self.links)
        index = 1 if self.keep.sum() <= 256 else 2
        links = float(live * (index + (2 if self.weighted else 0)))
        parts = {"content": content, "address": address, "links": links}
        return parts | {"total": sum(parts.values())}

    @torch.no_grad()
    def open(self) -> tuple[Tensor, AssociativeNetwork]:
        """Rebuild a working memory from what would be stored; every exam uses this."""
        w = self.world
        content = w.content.clone()
        key = torch.tensor(w.network.keys[: len(w.texts)].copy())
        from_code = key.clone()
        for kind in KINDS:
            rows = [i for i, x in enumerate(self.kinds) if x == kind]
            if not rows:
                continue
            how, m = parse_level(CONTENT_LEVELS[self.content[kind]])
            if how == "raw":
                content[rows] = quantise(w.content[rows], m)
            else:
                if self.codecs is None:
                    raise ValueError("this draft uses an alphabet but was made without codecs")
                codec = self.codecs[how]
                content[rows], from_code[rows] = codec.decode(codec.encode(w.content[rows], m))
        level = ADDRESS_LEVELS[self.address]
        key = from_code if level == "code" else quantise(key, int(level[3:]))
        net = AssociativeNetwork(
            world_network_config(degree=TOPIC_DEGREE, hops=self.hops, direct=self.direct)
        )
        for i, text in enumerate(w.texts):
            net.add(key[i].numpy(), text=text)
        for (i, j), weight in self.links.items():
            if self.keep[i] and self.keep[j]:
                net.link(i, j, weight if self.weighted else 1.0)
        net.alive[: net.n] = self.keep
        return content, net


def _clusters(links: dict[tuple[int, int], float], n: int) -> list[set[int]]:
    """Groups of at least three notes that can reach each other through links."""
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in links:
        parent[root(i)] = root(j)
    out: dict[int, set[int]] = {}
    for i in range(n):
        out.setdefault(root(i), set()).add(i)
    return [g for g in out.values() if len(g) > 2]


Settings = tuple[int, int, float]
"""(hops, notes recalled, weight of plain similarity)."""


@dataclass
class Experience:
    """What a compressor carries to the next topic: which methods paid off and how far to go."""

    value: dict[str, tuple[float, float]] = field(default_factory=dict)
    step: dict[str, float] = field(default_factory=dict)
    levels: dict[str, int] = field(default_factory=dict)
    settings: dict[str, Settings] = field(default_factory=dict)


class Trial(NamedTuple):
    """One line of a compressor's log."""

    runs: int
    method: str
    kept: bool
    success: float
    bytes: float


class Compressor:
    """Searches for a smaller way to store a topic, judging only by whether programs still work.

    ``mode="careful"`` undoes changes that break tasks; ``mode="blind"`` makes the same number of
    trials but keeps every change, as a control.
    """

    def __init__(
        self,
        draft: Draft,
        questions: Iterator[Question],
        mode: Literal["careful", "blind"] = "careful",
        seed: int = 0,
        experience: Experience | None = None,
        slack: float = 0.02,
        probe: int = 96,
    ) -> None:
        self.draft, self.questions, self.mode = draft, questions, mode
        self.slack, self.probe = slack, probe
        self.rng, self.runs, self.trials = np.random.default_rng(seed), 0, 0
        old = experience or Experience()
        self.value = {m: list(old.value.get(m, (0.0, 0.0))) for m in METHODS}
        self.step = {m: old.step.get(m, 1.0) for m in METHODS}
        self.levels, self.settings = dict(old.levels), dict(old.settings)
        self.log: list[Trial] = []
        self.useful: list[list[int]] = []
        """Notes recalled for tasks that worked."""
        self.anchor = draft
        self._remember_success([self.draft], 256)

    def experience(self) -> Experience:
        """What to hand to the compressor of the next topic."""
        levels = self.levels | {f"content:{k}": v for k, v in self.draft.content.items()}
        return Experience(
            {m: (0.3 * a, 0.3 * b) for m, (a, b) in self.value.items()},
            dict(self.step),
            levels | {"address": self.draft.address},
            dict(self.settings),
        )

    def attempt(
        self, draft: Draft, questions: Sequence[Question], k: int | None = None
    ) -> tuple[list[bool], list[list[int]]]:
        """Solve ``questions`` with the stored form of ``draft``: (worked, notes recalled)."""
        w = self.draft.world
        content, net = draft.open()
        found = [
            net.recall(w.address([f"project {p}", *cues(t.text)]), k or draft.k)
            for p, _, t in questions
        ]
        memories = [content[x].reshape(-1, content.size(-1)) if x else None for x in found]
        codes = solve_in_text(w.brain, memories, [t for *_, t in questions])
        worked = [
            passes(w.libraries[li], t, c) for (_, li, t), c in zip(questions, codes, strict=True)
        ]
        return worked, found

    def _remember_success(self, drafts: Sequence[Draft], n: int) -> list[FloatArray]:
        """Score every draft on the same ``n`` fresh tasks, so that luck cancels out."""
        questions, out = [next(self.questions) for _ in range(n)], []
        for d in drafts:
            worked, found = self.attempt(d, questions)
            self.runs += n
            out.append(np.array(worked, float))
            self.useful += [f for f, ok in zip(found, worked, strict=True) if ok]
        self.useful = self.useful[-800:]
        return out

    def _guard(self) -> None:
        """Compare with the best form so far: small losses must not add up unnoticed."""
        now, then = self._remember_success([self.draft, self.anchor], 256)
        if self.mode == "blind":
            return
        if now.mean() < then.mean() - 2.5 * self.slack:
            self.draft = self.anchor
        elif now.mean() >= then.mean() - self.slack:
            self.anchor = self.draft

    def _choose(self) -> str:
        v = np.array([(self.value[m][0] + 0.15) / (self.value[m][1] + 1) for m in METHODS])
        if self.mode == "blind" or self.rng.random() < 0.2:
            return METHODS[int(self.rng.integers(len(METHODS)))]
        return METHODS[int(self.rng.choice(len(v), p=v / v.sum()))]

    def _target(self, method: str, now: int, top: int, jump: int) -> int:
        """The level to try: one that held before, or a few steps down."""
        if self.levels.get(method, 0) > now and self.rng.random() < 0.5:
            return min(top, self.levels[method])
        return min(top, now + int(self.rng.integers(1, 2 * jump + 2)))

    def _vary_settings(self, d: Draft, shape: str) -> None:
        if shape in self.settings and self.rng.random() < 0.6:
            d.hops, d.k, d.direct = self.settings[shape]
        else:
            d.hops, d.k = int(self.rng.integers(1, 7)), int(self.rng.integers(4, 9))
            d.direct = float(self.rng.choice([0.01, 0.03, 0.1, 0.3]))

    def _propose(self, method: str) -> Draft | None:
        d, size = self.draft.clone(), self.step[method]
        jump = max(1, round(size))
        if method.startswith("content:"):
            kind = method.split(":")[1]
            top = len(CONTENT_LEVELS) - 1 if d.codecs is not None else 2
            if d.content[kind] >= top:
                return None
            d.content[kind] = self._target(method, d.content[kind], top, jump)
        elif method == "address":
            coded = all(parse_level(CONTENT_LEVELS[c])[0] != "raw" for c in d.content.values())
            top = len(ADDRESS_LEVELS) - (1 if coded else 2)
            if d.address >= top:
                return None
            d.address = self._target(method, d.address, top, jump)
        elif method == "thin links":
            weakest_first = sorted(d.links, key=lambda e: d.links[e])
            cut = max(1, int(len(weakest_first) * min(0.8, 0.12 * size)))
            d.links = {e: d.links[e] for e in weakest_first[cut:]}
        elif method == "hub links":
            # The note recalled most often in successful tasks becomes a hub for its group.
            used = Counter(i for found in self.useful for i in found)
            for group in _clusters(d.links, len(d.keep)):
                hub = max(group, key=lambda i: (used[i], -i))
                kept = {e: w for e, w in d.links.items() if e[0] not in group}
                d.links = kept | {(min(i, hub), max(i, hub)): 1.0 for i in group if i != hub}
            self._vary_settings(d, "hub")
        elif method == "drop weights":
            d.weighted = False
        elif method == "drop notes":
            live = np.nonzero(d.keep)[0]
            n = min(len(live) - 1, max(1, int(2 * size)))
            d.keep[self.rng.choice(live, n, replace=False)] = False
        else:
            self._vary_settings(d, "general")
        return d

    def trial(self) -> Trial | None:
        """Try one change. Returns ``None`` if the chosen method had nothing left to offer."""
        method = self._choose()
        before, tuning = self.draft.size()["total"], method == "recall settings"
        new = self._propose(method)
        if new is None or (not tuning and new.size()["total"] >= before):
            self.value[method][1] += 0.5
            return None
        then, now = self._remember_success([self.draft, new], self.probe)
        change = float(now.mean() - then.mean())
        kept = change >= (0.02 if tuning else -self.slack) or self.mode == "blind"
        if kept:
            self.draft = new
            if method in ("recall settings", "hub links"):
                shape = "hub" if method == "hub links" else "general"
                self.settings[shape] = (new.hops, new.k, new.direct)
            if not tuning:
                self.step[method] = min(6.0, self.step[method] * 1.5)
            saved = np.log2(before / max(1.0, new.size()["total"]))
            self.value[method][0] += float(saved) + max(0.0, change)
        else:
            self.step[method] = max(0.5, self.step[method] * 0.6)
        self.value[method][1] += 1
        self.trials += 1
        entry = Trial(self.runs, method, kept, 100 * float(now.mean()), self.draft.size()["total"])
        self.log.append(entry)
        if self.trials % 10 == 0:
            self._guard()
        return entry
