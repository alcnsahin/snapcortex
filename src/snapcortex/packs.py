"""Plug-in topic packs: one compressed topic in one file.

A pack is a short JSON header followed by bits. The bits are the contents of the notes, their
addresses and their links; there is no readable text in them. Only the brain and the alphabets that
wrote a pack can read it. ``docs/pack-format.md`` describes the layout byte by byte.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from .brain import Brain
from .codec import Codecs
from .compression import (
    ADDRESS_LEVELS,
    CONTENT_LEVELS,
    KINDS,
    TOPIC_DEGREE,
    Draft,
    parse_level,
)
from .network import AssociativeNetwork, NetworkConfig
from .signs import Signs
from .tokenizer import BOS, decode
from .worlds import world_network_config

MAGIC = b"SNPCTX01"
SUFFIX = ".scx"
_LENGTH = struct.Struct("<I")


class PackError(ValueError):
    """The file is not a pack, or its bytes were changed."""


@dataclass
class PackHeader:
    """Everything needed to read the bits of a pack."""

    name: str
    content: dict[str, str]
    """Storage level per kind of note."""
    address: str
    """Storage level of the addresses."""
    weighted: bool
    """Whether links carry weights."""
    counts: dict[str, int]
    """Notes per kind."""
    links: int
    shape: tuple[int, int]
    """(slots, d) of a note's content."""
    recall: dict[str, float]
    """Recall settings the topic was compressed with: ``hops``, ``k`` and ``direct``."""
    sha256: str = ""
    """Digest of the bits after the header."""
    signs: dict[str, Any] | None = None
    """New signs carried by the pack: ``{"vectors": n, "outputs": [token ids], "d": d}``."""
    world: dict[str, Any] | None = None
    """How to rebuild the invented libraries for an exam. Holds no knowledge used for answers."""
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def notes(self) -> int:
        """Number of notes in the pack."""
        return sum(self.counts.values())

    @property
    def k(self) -> int:
        """How many notes to recall per question."""
        return int(self.recall["k"])


@dataclass
class Pack:
    """An opened topic: contents of the notes and the network that recalls them."""

    header: PackHeader
    content: Tensor
    network: AssociativeNetwork
    signs: Signs | None = None

    def memory(self, notes: Sequence[int]) -> Tensor | None:
        """The vectors of some notes, ready to be put in front of a task."""
        return self.content[list(notes)].reshape(-1, self.content.size(-1)) if notes else None


# --- Numbers to bits and back --------------------------------------------------------------------
def _pack_numbers(x: Tensor, bits: int) -> bytes:
    """Rows of numbers to bytes, with the rounding of :func:`compression.quantise`."""
    if bits == 16:
        return x.half().numpy().tobytes()
    if bits == 1:
        scale = x.abs().mean(-1).half().numpy().tobytes()
        return scale + np.packbits(x.numpy() > 0).tobytes()
    top, n = x.abs().amax(-1, keepdim=True).clamp_min(1e-9), 2 ** (bits - 1) - 0.5
    q = (x / top * n - 0.5).round().clamp(-n - 0.5, n - 0.5).numpy().astype(int) + 2 ** (bits - 1)
    flags = (q[..., None] >> np.arange(bits)) & 1
    return top[:, 0].half().numpy().tobytes() + np.packbits(flags.astype(np.uint8)).tobytes()


class _Reader:
    """Reads the parts of a pack's body in order."""

    def __init__(self, body: bytes) -> None:
        self.body, self.at = body, 0

    def take(self, kind: type[np.generic], n: int) -> NDArray[Any]:
        try:
            a = np.frombuffer(self.body, kind, n, self.at)
        except ValueError as e:
            raise PackError("the pack is shorter than its header says") from e
        self.at += a.nbytes
        return a

    def flags(self, n: int) -> NDArray[np.uint8]:
        return np.unpackbits(self.take(np.uint8, (n + 7) // 8))[:n]

    def numbers(self, n: int, d: int, bits: int) -> Tensor:
        if bits == 16:
            return torch.tensor(self.take(np.float16, n * d).astype(np.float32).reshape(n, d))
        top = torch.tensor(self.take(np.float16, n).astype(np.float32))[:, None]
        flags = self.flags(n * d * bits).reshape(n, d, bits)
        if bits == 1:
            return torch.tensor(flags[..., 0] * 2.0 - 1).float() * top
        q = (flags.astype(int) << np.arange(bits)).sum(-1) - 2 ** (bits - 1)
        return torch.tensor(q + 0.5).float() / (2 ** (bits - 1) - 0.5) * top


# --- Writing -------------------------------------------------------------------------------------
@torch.no_grad()
def save_pack(
    draft: Draft,
    path: str | Path,
    name: str,
    signs: Signs | None = None,
    world: Mapping[str, Any] | None = None,
    **info: Any,
) -> int:
    """Write the notes that ``draft`` keeps to one file and return its size in bytes."""
    w = draft.world
    live = sorted(np.nonzero(draft.keep)[0].tolist(), key=lambda i: KINDS.index(draft.kinds[i]))
    place = {i: j for j, i in enumerate(live)}
    body = b""
    for kind in KINDS:
        rows = [i for i in live if draft.kinds[i] == kind]
        if not rows:
            continue
        how, m = parse_level(CONTENT_LEVELS[draft.content[kind]])
        x = w.content[rows]
        if how == "raw":
            body += _pack_numbers(x.reshape(-1, x.size(-1)), m)
        else:
            if draft.codecs is None:
                raise ValueError("this draft uses an alphabet but was made without codecs")
            codes = draft.codecs[how].encode(x, m)[:, :m]
            body += np.packbits((codes > 0).numpy()).tobytes()
    address = ADDRESS_LEVELS[draft.address]
    if address != "code":
        body += _pack_numbers(torch.tensor(w.network.keys[live]), int(address[3:]))
    links = [
        (place[i], place[j], weight)
        for (i, j), weight in sorted(draft.links.items())
        if i in place and j in place
    ]
    index = np.uint8 if len(live) <= 256 else np.uint16
    body += np.array([x[:2] for x in links], index).tobytes()
    if draft.weighted:
        body += np.array([x[2] for x in links], np.float16).tobytes()
    carried = None
    if signs is not None:
        table = torch.cat((signs.vectors, signs.outputs)).detach()
        body += _pack_numbers(table, 4)
        carried = {"vectors": len(signs.vectors), "outputs": signs.output_ids, "d": table.size(1)}
    slots, d = w.content.shape[1:]
    header = PackHeader(
        name=name,
        content={k: CONTENT_LEVELS[v] for k, v in draft.content.items()},
        address=address,
        weighted=draft.weighted,
        counts={k: sum(draft.kinds[i] == k for i in live) for k in KINDS},
        links=len(links),
        shape=(slots, d),
        recall={"hops": draft.hops, "k": draft.k, "direct": draft.direct},
        signs=carried,
        world=dict(world) if world else None,
        info=info,
    )
    return write_pack_file(path, header, body)


def write_pack_file(path: str | Path, header: PackHeader, body: bytes) -> int:
    """Join a header and a body, filling in the digest; returns the size of the file."""
    header.sha256 = hashlib.sha256(body).hexdigest()
    fields = {k: v for k, v in asdict(header).items() if v not in (None, {})}
    text = json.dumps(fields, ensure_ascii=False).encode()
    data = MAGIC + _LENGTH.pack(len(text)) + text + body
    Path(path).write_bytes(data)
    return len(data)


# --- Reading -------------------------------------------------------------------------------------
def read_header(path: str | Path, check: bool = True) -> tuple[PackHeader, bytes]:
    """The header and the raw body. Raises :class:`PackError` if a byte of the body changed."""
    data = Path(path).read_bytes()
    start = len(MAGIC) + _LENGTH.size
    if len(data) < start or not data.startswith(MAGIC):
        raise PackError(f"{path} is not a Snapcortex pack")
    (size,) = _LENGTH.unpack(data[len(MAGIC) : start])
    try:
        fields = json.loads(data[start : start + size])
        header = PackHeader(**fields)
        header.shape = (int(header.shape[0]), int(header.shape[1]))
    except (ValueError, TypeError) as e:
        raise PackError(f"the header of {path} is damaged") from e
    body = data[start + size :]
    if check and hashlib.sha256(body).hexdigest() != header.sha256:
        raise PackError(f"{path} is damaged: its contents do not match the digest")
    return header, body


@torch.no_grad()
def load_pack(path: str | Path, codecs: Codecs, check: bool = True) -> Pack:
    """Open a pack using nothing but the bits in the file.

    ``check=False`` skips the digest and links to missing notes; it exists for damage experiments.
    """
    h, body = read_header(path, check)
    r, (slots, d) = _Reader(body), h.shape
    dim = world_network_config().dim
    contents, keys = [], []
    for kind in KINDS:
        n = h.counts[kind]
        if not n:
            continue
        how, m = parse_level(h.content[kind])
        if how == "raw":
            contents.append(r.numbers(n * slots, d, m).view(n, slots, d))
            keys.append(torch.zeros(n, dim))
        else:
            codec = codecs[how]
            code = torch.zeros(n, codec.config["bits"])
            code[:, :m] = torch.tensor(r.flags(n * m).reshape(n, m) * 2.0 - 1)
            content, address = codec.decode(code)
            contents.append(content)
            keys.append(address)
    key = torch.cat(keys) if h.address == "code" else r.numbers(h.notes, dim, int(h.address[3:]))
    net = AssociativeNetwork(
        world_network_config(
            degree=TOPIC_DEGREE, hops=int(h.recall["hops"]), direct=h.recall["direct"]
        )
    )
    for i in range(h.notes):
        net.add(key[i].numpy())
    index = np.uint8 if h.notes <= 256 else np.uint16
    pairs = r.take(index, 2 * h.links).reshape(-1, 2)
    weights = r.take(np.float16, h.links).astype(float) if h.weighted else np.ones(h.links)
    for (i, j), w in zip(pairs, weights, strict=True):
        if max(i, j) >= h.notes:
            if check:
                raise PackError(f"{path} links to a note that does not exist")
            continue
        net.link(int(i), int(j), float(w))
    signs = None
    if h.signs is not None:
        n, ids = h.signs["vectors"], h.signs["outputs"]
        table = r.numbers(n + len(ids), h.signs["d"], 4)
        signs = Signs(h.signs["d"], n, ids)
        signs.vectors.copy_(table[:n])
        signs.outputs.copy_(table[n:])
    return Pack(h, torch.cat(contents), net, signs)


# --- Using several packs, and checking what is inside --------------------------------------------
def plug(
    packs: Sequence[Pack], coarsest: bool = False, shallowest: bool = False
) -> tuple[Tensor, AssociativeNetwork]:
    """Plug several packs into one memory. Nodes sit side by side, with no links between packs.

    ``coarsest`` reduces all addresses to signs if the packs store them differently; otherwise the
    more finely stored addresses look closer to every question. ``shallowest`` uses the fewest hops
    any pack asks for, so that a deep setting does not wander into a neighbouring pack.
    """
    if not packs:
        raise ValueError("no packs to plug in")
    if len(packs) == 1:
        return packs[0].content, packs[0].network
    coarse = coarsest and len({p.header.address for p in packs}) > 1
    net = AssociativeNetwork(NetworkConfig(**asdict(packs[0].network.config)))
    if shallowest:
        net.config.hops = min(p.network.config.hops for p in packs)
    shift = 0
    for p in packs:
        n = p.network
        for key in n.keys[: n.n]:
            signs = np.where(key > 0, 1.0, -1.0) / np.sqrt(len(key))
            net.add(signs if coarse else key)
        part = slice(shift, shift + n.n)
        near = n.neighbours[: n.n]
        net.neighbours[part] = np.where(near >= 0, near + shift, -1)
        net.weights[part], net.alive[part] = n.weights[: n.n], n.alive[: n.n]
        shift += n.n
    return torch.cat([p.content for p in packs]), net


_NOTE_FORM = {
    "rule": r"library([a-z]+):.*numbersarepassed(astheyare|onelarger|astext)",
    "project": r"project([a-z]+?)uses?library([a-z]{6})",
    "function": r"^[.>]*[a-z]+\((n|x|x,n|n,x)?\):[a-z]",
}


def find_problems(pack: Pack, brain: Brain) -> list[str]:
    """Look for missing or meaningless knowledge in an undamaged pack.

    The brain reads its own notes back; a note without the expected form, a project whose library
    has no rule note and a note without links are reported.
    """
    spelled = brain.generate(list(pack.content), [[BOS]] * len(pack.content), -1, 48)
    kinds = [k for k in KINDS for _ in range(pack.header.counts[k])]
    problems, rules, uses = [], set(), {}
    for i, (kind, ids) in enumerate(zip(kinds, spelled, strict=True)):
        m = re.search(_NOTE_FORM[kind], decode(ids))
        if m is None:
            problems.append(f"note {i} ({kind}) cannot be read")
        elif kind == "rule":
            rules.add(m[1])
        elif kind == "project":
            uses[m[1]] = m[2]
        if pack.network.alive[i] and not (pack.network.neighbours[i] >= 0).any():
            problems.append(f"note {i} has no links")
    missing = [(p, lib) for p, lib in uses.items() if lib not in rules]
    return problems + [f"project {p}: its library {lib} has no rule note" for p, lib in missing]
