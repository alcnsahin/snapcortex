"""An associative network: memory that lives outside the model and wires itself through use.

* **Node**: the address of one piece of understanding (a unit vector) plus free-form metadata.
* **Link**: a weight between two nodes that were experienced together or were useful together.

Recall has two stages:

1. *Wake and spread.* Each cue wakes the nodes most similar to it (a modern Hopfield step, that is,
   a softmax over all nodes). The activity then flows along the links and forms a *context*.
2. *Recall in context.* A node's score is the activity it received plus its own similarity to a
   cue. Among a thousand nodes that resemble the cue, the one that belongs to the context wins.

The first step on its own is ordinary vector search. What differs is the spreading, the learned
links and the context term in the second stage.
"""

from __future__ import annotations

import json
from collections.abc import Collection, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.floating[Any]]


@dataclass
class NetworkConfig:
    """Settings of an :class:`AssociativeNetwork`."""

    dim: int = 256
    degree: int = 32
    """Most links a node can hold; the weakest one is dropped."""
    beta: float = 1.0
    """How sharply cues wake nodes (0: similarity itself)."""
    tie: float = 40.0
    """How close two nodes must be to count as matching a cue equally well."""
    direct: float = 1.0
    """Weight of plain similarity in the final score."""
    seeds: int = 16
    """Nodes woken per cue."""
    alpha: float = 0.6
    """Share of the activity that spreads; the rest stays with the cues."""
    hops: int = 3
    active: int = 64
    """Lateral inhibition: only this many nodes stay active at each hop."""
    fan: float = 1.0
    """How much a node divides its activity among its links (0: not at all, 1: fully)."""
    own: float = 0.6
    """Rate of links from a finished task to the parts that helped."""
    back: float = 0.2
    """Rate of the same links in the other direction."""
    eta: float = 0.3
    """Rate at which nodes that were useful together are linked."""
    weaken: float = 0.1
    """Rate at which a recalled but useless node loses its links."""
    tau: float = 0.0
    """Forgetting time, counted in events; 0 disables forgetting."""
    carry: float = 0.0
    """How much of the previous task's useful nodes stays awake."""
    trace: float = 0.7
    """Decay of the short-term trace that links consecutive experiences."""


class AssociativeNetwork:
    """A growing set of addressed nodes with weighted links, stored in plain NumPy arrays."""

    _ARRAYS = ("keys", "neighbours", "weights", "touched", "uses", "alive", "lived")

    def __init__(self, config: NetworkConfig | None = None) -> None:
        self.config = c = config or NetworkConfig()
        self.n = 0
        self.clock = 0
        self.keys = np.zeros((16, c.dim), np.float32)
        self.neighbours = np.full((16, c.degree), -1, np.int32)
        self.weights = np.zeros((16, c.degree), np.float32)
        self.touched = np.zeros(16, np.int64)
        self.uses = np.zeros(16, np.float32)
        self.lived = np.zeros(16, bool)
        self.alive = np.zeros(16, bool)
        self.warm = np.zeros(16)
        self.meta: list[dict[str, Any]] = []
        self._trace: dict[int, float] = {}

    def __len__(self) -> int:
        return self.n

    # --- Writing ---------------------------------------------------------------------------------
    def _grow(self) -> None:
        for name in (*self._ARRAYS, "warm"):
            old = getattr(self, name)
            fill = -1 if name == "neighbours" else 0
            new = np.full((2 * len(old), *old.shape[1:]), fill, old.dtype)
            new[: len(old)] = old
            setattr(self, name, new)

    def add(self, key: ArrayLike, kind: str = "note", **meta: Any) -> int:
        """Store a node at address ``key`` and return its index."""
        if self.n == len(self.keys):
            self._grow()
        i, self.n = self.n, self.n + 1
        vector = np.asarray(key, np.float32)
        self.keys[i] = vector / (np.linalg.norm(vector) + 1e-9)
        self.alive[i], self.touched[i] = True, self.clock
        self.meta.append({"kind": kind, **meta})
        return i

    def experience(self, i: int, strength: float = 0.5) -> None:
        """Link the node being experienced now to those experienced just before it."""
        self.clock += 1
        for j, s in list(self._trace.items()):
            if j != i:
                self.link(i, j, strength * s)
            s *= self.config.trace
            if s < 0.05:
                del self._trace[j]
            else:
                self._trace[j] = s
        self._trace[i] = 1.0

    def end_session(self) -> None:
        """Clear the short-term trace: what follows is not linked to what came before."""
        self._trace.clear()

    def _decay(self, i: int) -> None:
        if self.config.tau and self.clock > self.touched[i]:
            self.weights[i] *= np.exp(-(self.clock - self.touched[i]) / self.config.tau)
        self.touched[i] = self.clock

    def _move(self, i: int, j: int, rate: float, target: float) -> None:
        """Move the one-way link ``i -> j`` towards ``target``."""
        self._decay(i)
        found = np.nonzero(self.neighbours[i] == j)[0]
        if len(found):
            slot = int(found[0])
        elif target == 0:
            return
        else:
            slot = int(np.argmin(np.where(self.neighbours[i] < 0, -1.0, self.weights[i])))
            if self.neighbours[i, slot] >= 0 and self.weights[i, slot] >= rate * target:
                return  # the new link would be weaker than the weakest one already here
            self.neighbours[i, slot], self.weights[i, slot] = j, 0.0
        old: np.floating[Any] = self.weights[i, slot]
        self.weights[i, slot] = old + rate * (target - old)

    def link(self, i: int, j: int, rate: float) -> None:
        """Strengthen the two-way link between ``i`` and ``j``; a weight never exceeds 1."""
        if i != j and rate > 0:
            self._move(i, j, rate, 1.0)
            self._move(j, i, rate, 1.0)

    def feedback(
        self, useful: Iterable[int], recalled: Iterable[int] = (), task: int | None = None
    ) -> None:
        """Learn from a finished task.

        The ``task`` node is linked to the ``useful`` nodes and those to each other; nodes that
        were ``recalled`` for nothing lose some of their link to the useful ones.
        """
        c = self.config
        self.clock += 1
        good = list(dict.fromkeys(useful))
        self.warm *= c.trace
        self.warm[good] += 1 - c.trace
        if task is not None:
            self.lived[task] = True
            for i in good:
                if i != task:
                    if c.own:
                        self._move(task, i, c.own, 1.0)
                    if c.back:
                        self._move(i, task, c.back, 1.0)
        for a, i in enumerate(good):
            self.uses[i] += 1
            for j in good[a + 1 :] if c.eta else ():
                self.link(i, j, c.eta)
        if c.weaken:
            for j in set(recalled) - set(good):
                for i in good:
                    self._move(i, j, c.weaken, 0.0)
                    self._move(j, i, c.weaken, 0.0)

    # --- Recall ----------------------------------------------------------------------------------
    def _spread(
        self, nodes: NDArray[np.intp], activity: FloatArray
    ) -> tuple[NDArray[np.int32], FloatArray]:
        """Carry activity one hop; a well-connected node divides its strength among its links."""
        to = self.neighbours[nodes]
        w: FloatArray = self.weights[nodes]
        if self.config.tau:
            age = self.clock - self.touched[nodes]
            w = w * np.exp(-age / self.config.tau)[:, None]
        fan = np.maximum(w.sum(1, keepdims=True), 1.0) ** self.config.fan
        flow = (w / fan * activity[:, None]).ravel()
        used = to.ravel() >= 0
        return to.ravel()[used], flow[used]

    def activate(
        self, similarity: FloatArray, dead: NDArray[np.bool_] | None = None
    ) -> tuple[FloatArray, FloatArray]:
        """Stage 1. ``similarity`` is (cues, nodes); returns (activity, part received by links)."""
        c, n = self.config, self.n
        gap = similarity - similarity.max(1, keepdims=True)
        # Distinctiveness: a cue that fits a thousand nodes equally well divides its strength.
        rivals = np.exp(c.tie * gap).sum(1, keepdims=True)
        waking = np.maximum(similarity, 0) * np.exp(c.beta * gap) / rivals
        start: FloatArray = np.zeros(n)
        lived = np.nonzero(self.lived[:n] & self.alive[:n])[0]
        for row in waking:
            top = np.argpartition(-row, min(c.seeds, n - 1))[: c.seeds]
            if len(lived):  # past tasks also wake: "what did I do when it was like this?"
                top = np.union1d(top, lived[np.argsort(-row[lived])[: c.seeds]])
            start[top] += row[top] / len(waking)
        start += c.carry * self.warm[:n]
        activity: FloatArray = start.copy()
        received: FloatArray = np.zeros(n)
        if dead is not None:
            activity[dead] = 0
        for _ in range(c.hops if c.alpha else 0):
            on = np.nonzero(activity > 1e-6)[0]
            if len(on) > c.active:
                on = on[np.argpartition(-activity[on], c.active)[: c.active]]
            to, flow = self._spread(on, activity[on])
            if dead is not None:  # a closed node receives nothing, so it passes nothing on
                flow = np.where(dead[to], 0, flow)
            received = c.alpha * np.bincount(to, flow, n)
            activity = (1 - c.alpha) * start + received
        return activity, received

    def recall(
        self,
        cues: ArrayLike,
        k: int = 8,
        exclude: Iterable[int] = (),
        kinds: Collection[str] | None = None,
    ) -> list[int]:
        """Stage 2: the ``k`` nodes that fit the cues and the context they wake, best first."""
        c, n = self.config, self.n
        if n == 0:
            return []
        queries = np.atleast_2d(np.asarray(cues, np.float32))
        queries = queries / (np.linalg.norm(queries, axis=1, keepdims=True) + 1e-9)
        similarity = queries @ self.keys[:n].T
        dead = ~self.alive[:n]
        dead[list(exclude)] = True
        similarity[:, dead] = -1.0
        _, received = self.activate(similarity, dead)
        if kinds is not None:
            dead = dead | np.array([m["kind"] not in kinds for m in self.meta])
        context = np.where(dead, 0, received + c.carry * self.warm[:n])
        if c.alpha:
            score = (context + c.direct * similarity).max(0)
        else:
            score = c.direct * similarity.max(0)
        score[dead] = -np.inf
        top = np.argsort(-score)[:k]
        return [int(i) for i in top if np.isfinite(score[i])]

    # --- Rest: merging and pruning ---------------------------------------------------------------
    def consolidate(self, threshold: float = 0.95, prune: float = 0.02) -> int:
        """Merge nodes of one kind that say the same thing and drop faded links."""
        n, merged = self.n, 0
        nodes = np.nonzero(self.alive[:n])[0]
        for i in nodes:
            self._decay(int(i))
        for s in range(0, len(nodes), 1024):
            block = nodes[s : s + 1024]
            similarity = self.keys[block] @ self.keys[nodes].T
            for row, column in zip(*np.nonzero(similarity >= threshold), strict=True):
                a, b = int(block[row]), int(nodes[column])
                same_kind = self.meta[a]["kind"] == self.meta[b]["kind"]
                if a < b and self.alive[a] and self.alive[b] and same_kind:
                    self.merge(b, a)
                    merged += 1
        self.neighbours[:n][self.weights[:n] < prune] = -1
        self.weights[:n][self.neighbours[:n] < 0] = 0
        return merged

    def merge(self, keep: int, gone: int) -> None:
        """Fold node ``gone`` into ``keep``, links included."""
        w = self.uses[[keep, gone]] + 1
        key = w[0] * self.keys[keep] + w[1] * self.keys[gone]
        self.keys[keep] = key / np.linalg.norm(key)
        self.uses[keep] = self.uses[[keep, gone]].sum()
        links = zip(self.neighbours[gone].copy(), self.weights[gone].copy(), strict=True)
        for j, w_ in links:
            if j >= 0 and j != keep:
                self._move(keep, int(j), float(w_), 1.0)
                self._move(int(j), keep, float(w_), 1.0)
        block = self.neighbours[: self.n]
        block[block == gone] = -1
        self.forget(gone)
        self.meta[keep].setdefault("merged", []).append(int(gone))

    def forget(self, i: int) -> None:
        """Close a node: it is never recalled and carries no activity."""
        self.alive[i] = False
        self.neighbours[i], self.weights[i] = -1, 0

    # --- On disk ---------------------------------------------------------------------------------
    def save(self, folder: str | Path) -> None:
        """Write ``network.npz`` and ``network.json``; each file is replaced atomically.

        Addresses are stored in half precision, so nodes that were almost tied can change places.
        """
        target = Path(folder)
        target.mkdir(parents=True, exist_ok=True)
        arrays = {a: getattr(self, a)[: self.n] for a in self._ARRAYS}
        arrays["keys"] = arrays["keys"].astype(np.float16)
        np.savez(target / "network.tmp.npz", clock=self.clock, **arrays)
        text = json.dumps({"config": asdict(self.config), "meta": self.meta}, ensure_ascii=False)
        (target / "network.tmp.json").write_text(text, encoding="utf-8")
        (target / "network.tmp.npz").replace(target / "network.npz")
        (target / "network.tmp.json").replace(target / "network.json")

    @classmethod
    def load(cls, folder: str | Path) -> AssociativeNetwork:
        """Read a network written by :meth:`save`."""
        source = Path(folder)
        info = json.loads((source / "network.json").read_text(encoding="utf-8"))
        net = cls(NetworkConfig(**info["config"]))
        with np.load(source / "network.npz") as z:
            if len(z["keys"]) == 0:
                return net
            net.n, net.clock, net.meta = len(z["keys"]), int(z["clock"]), info["meta"]
            for a in cls._ARRAYS:
                setattr(net, a, z[a].astype(np.float32) if a == "keys" else z[a].copy())
        net.warm = np.zeros(net.n)
        return net
