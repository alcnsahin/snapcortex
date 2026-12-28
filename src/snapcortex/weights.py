"""Loading and saving weights as ``safetensors`` files, which hold numbers only and run no code."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn

from .brain import Brain
from .codec import Codec
from .coder import AbstainingCoder, SymbolicCoder, trainable_copy
from .gate import Gate
from .transfer import TransferGate

FORMAT = "snapcortex-weights-1"


def save_weights(model: nn.Module, path: str | Path, kind: str, config: dict[str, Any]) -> None:
    """Write a model's numbers and the settings needed to rebuild it."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.contiguous().clone() for k, v in model.state_dict().items()}
    meta = {"format": FORMAT, "kind": kind, "config": json.dumps(config, sort_keys=True)}
    save_file(state, target, metadata=meta)


def read_weights(path: str | Path) -> tuple[str, dict[str, Any], dict[str, Tensor]]:
    """(kind, config, numbers) of a weights file."""
    with safe_open(path, framework="pt") as f:
        meta = f.metadata() or {}
        if meta.get("format") != FORMAT:
            raise ValueError(f"{path} is not a Snapcortex weights file")
        return meta["kind"], json.loads(meta["config"]), {k: f.get_tensor(k) for k in f.keys()}  # noqa: SIM118


def _expect(path: str | Path, kind: str, *allowed: str) -> None:
    if kind not in allowed:
        raise ValueError(f"{path} holds {kind!r} weights, expected {' or '.join(allowed)}")


def load_brain(path: str | Path) -> Brain:
    """A :class:`Brain` in evaluation mode."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "brain")
    brain = Brain(**config)
    brain.load_state_dict(state)
    return brain.eval()


def load_codec(path: str | Path) -> Codec:
    """One alphabet in evaluation mode."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "codec")
    codec = Codec(**config)
    codec.load_state_dict(state)
    return codec.eval()


def load_codecs(linear: str | Path, short: str | Path) -> dict[str, Codec]:
    """Both alphabets, by name."""
    return {"linear": load_codec(linear), "short": load_codec(short)}


def load_coder(path: str | Path, brain: Brain) -> SymbolicCoder:
    """A symbolic coder; ``brain`` gives the shape, the file every number."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "coder")
    coder = SymbolicCoder(trainable_copy(brain), config["bits"])
    coder.load_state_dict(state)
    return coder.eval()


def load_abstaining(path: str | Path, brain: Brain) -> AbstainingCoder:
    """An abstaining coder. A plain coder's file also works: its decision starts undecided."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "abstaining", "coder")
    coder = AbstainingCoder(trainable_copy(brain), config["bits"])
    missing, unexpected = coder.load_state_dict(state, strict=kind == "abstaining")
    if unexpected or not set(missing) <= {"lacking.weight", "lacking.bias"}:
        raise ValueError(f"{path} does not fit: missing {missing}, unexpected {unexpected}")
    return coder.eval()


def load_gate(path: str | Path) -> Gate:
    """A gatekeeper in evaluation mode."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "gate")
    gate = Gate(config["d_note"])
    gate.load_state_dict(state)
    return gate.eval()


def load_transfer_gate(path: str | Path) -> tuple[TransferGate, dict[str, Any]]:
    """A gate of III-A-2-N in evaluation mode, and how it was trained."""
    kind, config, state = read_weights(path)
    _expect(path, kind, "transfer gate")
    gate = TransferGate(config["d_note"])
    gate.load_state_dict(state)
    return gate.eval(), config
