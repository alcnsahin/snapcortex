"""Learned alphabets: a note as a short string of bits instead of a few thousand numbers.

The writing side turns a note's vectors into ``m`` bits, the reading side turns them back. Nobody
says what a code means; the only measure is whether the brain can still solve the task and repeat
the note. During training the length is cut at random, so the important bits gather at the front
and one alphabet serves every length. The address is recovered from the code as well.

Two alphabets are used together. The *linear* one is longer but does not confuse name combinations
it has never seen, so rule notes use it. The *short* one is enough for function notes.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TypedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

SHORT_SIZES = (16, 20, 24, 32, 40, 48, 64, 96, 128, 256)
LINEAR_SIZES = (96, 128, 192, 256, 384)


class CodecConfig(TypedDict):
    """Shape of a :class:`Codec`; saved with its weights."""

    d: int
    slots: int
    address: int
    bits: int
    hidden: int


class Codec(nn.Module):
    """Content vectors <-> bits. ``hidden=0`` gives the linear alphabet."""

    mean: Tensor
    std: Tensor

    def __init__(
        self, d: int = 128, slots: int = 4, address: int = 64, bits: int = 256, hidden: int = 1024
    ) -> None:
        super().__init__()
        self.config: CodecConfig = {
            "d": d,
            "slots": slots,
            "address": address,
            "bits": bits,
            "hidden": hidden,
        }
        size = d * slots
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("std", torch.ones(size))
        self.encoder: nn.Module
        self.decoder: nn.Module
        if not hidden:
            self.encoder, self.decoder = nn.Linear(size, bits), nn.Linear(2 * bits, size + address)
            return
        self.encoder = nn.Sequential(nn.Linear(size, hidden), nn.GELU(), nn.Linear(hidden, bits))
        self.decoder = nn.Sequential(
            nn.Linear(2 * bits, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Linear(hidden, size + address),
        )

    @property
    def sizes(self) -> tuple[int, ...]:
        """The lengths this alphabet was trained at."""
        return SHORT_SIZES if self.config["hidden"] else LINEAR_SIZES

    def encode(self, content: Tensor, m: int, soft: bool = False) -> Tensor:
        """Vectors (N, slots, d) -> codes (N, bits): the first ``m`` entries are ±1, the rest 0.

        ``soft`` keeps a gradient through the rounding (training only).
        """
        z = self.encoder((content.flatten(1).float() - self.mean) / self.std)
        x = torch.tanh(F.layer_norm(z, z.shape[-1:]))
        b = torch.where(x > 0, 1.0, -1.0)
        if soft:
            b = x + (b - x).detach()
        return torch.cat((b[:, :m], torch.zeros_like(b[:, m:])), 1)

    def decode_normalised(self, code: Tensor) -> tuple[Tensor, Tensor]:
        """Codes -> (standardised flat content, unit address). Cut positions are marked as such."""
        y = self.decoder(torch.cat((code, (code == 0).float()), 1))
        n = self.config["d"] * self.config["slots"]
        return y[:, :n], F.normalize(y[:, n:].float(), dim=-1)

    def decode(self, code: Tensor) -> tuple[Tensor, Tensor]:
        """Codes -> (content vectors (N, slots, d), addresses (N, address))."""
        y, address = self.decode_normalised(code)
        content = (y * self.std + self.mean).view(-1, self.config["slots"], self.config["d"])
        return content, address

    def round_trip(self, content: Tensor, m: int) -> Tensor:
        """What the brain gets to read after a note was stored in ``m`` bits."""
        return self.decode(self.encode(content, m))[0]


Codecs = Mapping[str, Codec]
"""The two alphabets by name: ``linear`` and ``short``."""
