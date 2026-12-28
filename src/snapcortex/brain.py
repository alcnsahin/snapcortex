"""The miniature brain: it stores what it reads as vectors of its own, not as text.

*Writing* turns a note into a few content vectors and one address. *Thinking* puts recalled vectors
straight in front of the task and writes code. The brain knows no library in advance, and its
weights never change during an exam.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .tokenizer import PAD

KeyValue = tuple[Tensor, Tensor]
_CLOSED = -1e4
"""Attention score of a masked position; finite so that a fully masked row stays numeric."""


class BrainConfig(TypedDict):
    """Shape of a :class:`Brain`; saved with its weights."""

    vocabulary: int
    d: int
    encoder_layers: int
    decoder_layers: int
    slots: int
    address: int


def rotary(q: Tensor, base: float = 10000.0, start: int = 0) -> Tensor:
    """Rotary position embedding for positions ``start``, ``start + 1``, ..."""
    d, t = q.size(-1), q.size(-2)
    frequency = 1.0 / base ** (torch.arange(0, d, 2).float() / d)
    angle = torch.arange(start, start + t).float()[:, None] * frequency[None]
    cos, sin = angle.cos(), angle.sin()
    x, y = q[..., 0::2], q[..., 1::2]
    return torch.stack((x * cos - y * sin, x * sin + y * cos), -1).flatten(-2)


class Block(nn.Module):
    """One pre-norm transformer layer with rotary positions."""

    def __init__(self, d: int, head_size: int = 32) -> None:
        super().__init__()
        self.heads = d // head_size
        self.norm_attention, self.norm_mlp = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.up, self.down = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)

    def forward(
        self,
        x: Tensor,
        mask: Tensor | None = None,
        causal: bool = False,
        past: KeyValue | None = None,
    ) -> tuple[Tensor, KeyValue]:
        """Apply the layer; ``past`` holds earlier keys and values, and the new ones come back."""
        batch, length, d = x.shape
        qkv = self.qkv(self.norm_attention(x)).view(batch, length, 3, self.heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        start = past[0].size(2) if past else 0
        q, k = rotary(q, start=start), rotary(k, start=start)
        if past:
            k, v = torch.cat((past[0], k), 2), torch.cat((past[1], v), 2)
        # Written out by hand: on a CPU its backward pass is much faster than the fused version.
        w = (q @ k.transpose(-1, -2)) / q.size(-1) ** 0.5
        if causal:
            w = w + torch.full((length, length), _CLOSED, dtype=w.dtype).triu(1)
        if mask is not None:
            w = w.masked_fill(~mask, _CLOSED)
        a = w.float().softmax(-1).to(v.dtype) @ v
        x = x + self.out(a.transpose(1, 2).reshape(batch, length, d))
        return x + self.down(F.gelu(self.up(self.norm_mlp(x)))), (k, v)


class Brain(nn.Module):
    """A writer (encoder) and a thinker (decoder) that share one embedding table."""

    def __init__(
        self,
        vocabulary: int,
        d: int = 160,
        encoder_layers: int = 2,
        decoder_layers: int = 4,
        slots: int = 4,
        address: int = 64,
    ) -> None:
        super().__init__()
        self.config: BrainConfig = {
            "vocabulary": vocabulary,
            "d": d,
            "encoder_layers": encoder_layers,
            "decoder_layers": decoder_layers,
            "slots": slots,
            "address": address,
        }
        self.embedding = nn.Embedding(vocabulary, d)
        self.queries = nn.Parameter(torch.randn(slots + 1, d) * 0.02)
        self.encoder = nn.ModuleList(Block(d) for _ in range(encoder_layers))
        self.decoder = nn.ModuleList(Block(d) for _ in range(decoder_layers))
        self.to_content, self.to_address = nn.Linear(d, d), nn.Linear(d, address)
        self.norm = nn.LayerNorm(d)
        self.scale = nn.Parameter(torch.tensor(2.5))
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.normal_(p, 0, 0.02)

    @property
    def d(self) -> int:
        """Width of the brain's vectors."""
        return self.config["d"]

    def write(self, ids: Tensor) -> tuple[Tensor, Tensor]:
        """Note tokens (N, L) -> content vectors (N, slots, d) and unit addresses (N, address)."""
        n, slots = len(ids), self.config["slots"]
        x = torch.cat((self.queries.expand(n, -1, -1), self.embedding(ids)), 1)
        always = torch.ones(n, len(self.queries), dtype=torch.bool)
        keep = torch.cat((always, ids != PAD), 1)
        for block in self.encoder:
            x, _ = block(x, mask=keep[:, None, None])
        return self.to_content(x[:, :slots]), F.normalize(
            self.to_address(x[:, slots]).float(), dim=-1
        )

    def think(
        self,
        memory: Tensor | None,
        ids: Tensor,
        where: Tensor | None = None,
        keep: Tensor | None = None,
    ) -> Tensor:
        """Next-token scores for ``ids`` given recalled vectors ``memory`` (B, M, d).

        ``keep`` marks the used positions of ``memory``; ``where`` selects the positions to score.
        """
        x = self.embedding(ids)
        mask = None
        if keep is not None and memory is not None:
            # Move the gaps to the front so that content is contiguous, as it is in an exam.
            order = keep.int().argsort(dim=1, stable=True)
            memory = memory.gather(1, order[..., None].expand_as(memory))
            on = torch.cat((keep.gather(1, order), torch.ones_like(ids, dtype=torch.bool)), 1)
            mask = on[:, None, None]
        if memory is not None:
            x = torch.cat((memory, x), 1)
        for block in self.decoder:
            x, _ = block(x, mask=mask, causal=True)
        if memory is not None:
            x = x[:, memory.size(1) :]
        if where is not None:
            x = x[where]
        return self.norm(x) @ self.embedding.weight.T

    @torch.no_grad()
    def generate(
        self,
        memories: Sequence[Tensor | None],
        prompts: Sequence[list[int]],
        stop: int,
        max_new: int = 64,
    ) -> list[list[int]]:
        """Greedy decoding; prompts and memories of equal size are processed together."""
        out: list[list[int]] = [[] for _ in prompts]
        groups: dict[tuple[int, int], list[int]] = {}
        for i, (p, m) in enumerate(zip(prompts, memories, strict=True)):
            groups.setdefault((len(p), 0 if m is None else len(m)), []).append(i)
        for (_, size), rows in groups.items():
            x = self.embedding(torch.tensor([prompts[i] for i in rows]))
            if size:
                stacked = torch.stack([m for i in rows if (m := memories[i]) is not None])
                x = torch.cat((stacked.to(x.dtype), x), 1)
            past: list[Any] = [None] * len(self.decoder)
            done = [False] * len(rows)
            for step in range(max_new):
                for layer, block in enumerate(self.decoder):
                    x, past[layer] = block(x, causal=step == 0, past=past[layer])
                chosen = (self.norm(x[:, -1]) @ self.embedding.weight.T).argmax(-1)
                for j, token in enumerate(chosen.tolist()):
                    if token == stop:
                        done[j] = True
                    elif not done[j]:
                        out[rows[j]].append(token)
                if all(done):
                    break
                x = self.embedding(chosen[:, None])
        return out


def pad(rows: Sequence[list[int]], length: int | None = None) -> Tensor:
    """Stack token lists into one tensor, padded on the right."""
    n = length or max(map(len, rows))
    return torch.tensor([r + [PAD] * (n - len(r)) for r in rows])


def stack_memories(memories: Sequence[Tensor | None], d: int) -> tuple[Tensor, Tensor]:
    """Stack memories of different length, aligned at the end; returns (vectors, used positions)."""
    n = max([1, *(len(m) for m in memories if m is not None)])
    stacked = torch.zeros(len(memories), n, d)
    keep = torch.zeros(len(memories), n, dtype=torch.bool)
    for i, m in enumerate(memories):
        if m is not None:
            stacked[i, n - len(m) :], keep[i, n - len(m) :] = m, True
    return stacked, keep
