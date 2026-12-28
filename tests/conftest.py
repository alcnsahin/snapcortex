"""Shared fixtures. Everything runs on one CPU thread, as the experiments did."""

from pathlib import Path

import pytest
import torch

from snapcortex.brain import Brain
from snapcortex.codec import Codec, Codecs
from snapcortex.coder import SymbolicCoder
from snapcortex.tokenizer import VOCABULARY
from snapcortex.training.common import quiet_cpu
from snapcortex.weights import load_brain, load_codecs, load_coder

ROOT = Path(__file__).parent.parent
WEIGHTS, PACKS, RESULTS = ROOT / "weights", ROOT / "packs", ROOT / "results"

quiet_cpu()


@pytest.fixture(scope="session")
def tiny_brain() -> Brain:
    """An untrained brain with the published shape: enough for everything but skill."""
    torch.manual_seed(0)
    return Brain(len(VOCABULARY), d=128).eval()


@pytest.fixture(scope="session")
def tiny_codecs() -> Codecs:
    torch.manual_seed(1)
    return {"linear": Codec(bits=384, hidden=0).eval(), "short": Codec().eval()}


@pytest.fixture(scope="session")
def brain() -> Brain:
    """The published brain."""
    return load_brain(WEIGHTS / "brain.safetensors")


@pytest.fixture(scope="session")
def codecs() -> Codecs:
    return load_codecs(WEIGHTS / "codec-linear.safetensors", WEIGHTS / "codec-short.safetensors")


@pytest.fixture(scope="session")
def coder(brain: Brain) -> SymbolicCoder:
    return load_coder(WEIGHTS / "coder.safetensors", brain)
