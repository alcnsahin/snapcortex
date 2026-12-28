"""A small world: libraries a brain has lived through once, and projects that use them.

The brain writes one note per rule, function and project into an associative network. Function notes
never name their library; which function belongs to which library is known only from having been
experienced together, that is, from the links. Later a project asks for code, the network recalls
notes, and the code is really run.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import Tensor

from .brain import Brain, pad
from .coder import prompt_ids
from .library import Library, Task, execute, invent_name, make_library, make_task
from .network import AssociativeNetwork, FloatArray, NetworkConfig
from .notes import function_note, project_note, rule_note
from .tokenizer import NEWLINE, decode, encode

WORLD_FUNCTIONS = 14
"""Functions per library; more than in training, so that not every note fits."""

Origin = tuple[int, str]
"""Where a note comes from: (library number, operation key, ``rule`` or ``project``)."""


def world_network_config(**changes: float) -> NetworkConfig:
    """Network settings for the miniature brain, tuned on separate worlds."""
    settings: dict[str, float] = {
        "dim": 64,
        "beta": 30.0,
        "direct": 0.03,
        "fan": 1.0,
        "alpha": 0.85,
        "hops": 5,
        "seeds": 8,
        "active": 256,
        "tie": 20.0,
        "eta": 0.2,
        "weaken": 0.1,
        "trace": 0.8,
        "own": 0.0,
        "back": 0.0,
        "degree": 24,
    }
    return NetworkConfig(**(settings | changes))  # type: ignore[arg-type]


@torch.no_grad()
def write_notes(brain: Brain, texts: Sequence[str]) -> tuple[Tensor, FloatArray]:
    """Content vectors and addresses of ``texts`` as this brain writes them."""
    content, address = [], []
    for i in range(0, len(texts), 256):
        m, a = brain.write(pad([encode(t) for t in texts[i : i + 256]]))
        content.append(m)
        address.append(a)
    return torch.cat(content), torch.cat(address).numpy()


@dataclass
class World:
    """Libraries, projects and everything the brain wrote about them."""

    brain: Brain
    libraries: list[Library]
    projects: list[tuple[str, int]]
    """(project name, number of the library it uses)."""
    network: AssociativeNetwork
    content: Tensor
    """Content vectors of every note: (notes, slots, d)."""
    texts: list[str]
    """The notes in words. The brain never reads these again; they are for people and tests."""
    origins: list[Origin]
    """Where each note comes from; used for scoring only."""

    def address(self, texts: list[str]) -> FloatArray:
        """Addresses the brain gives to cue texts."""
        return write_notes(self.brain, texts)[1]

    def needed(self, library: int, task: Task) -> list[int]:
        """The notes that are necessary and sufficient for ``task`` (an oracle, for scoring)."""
        keys = {k for k, _ in task.program} | {"rule"}
        return [i for i, (li, k) in enumerate(self.origins) if li == library and k in keys]

    def draw_task(self, rng: random.Random, steps: int | None = None) -> tuple[str, int, Task]:
        """A random project, the number of its library, and a task for it."""
        project, li = rng.choice(self.projects)
        return project, li, make_task(rng, self.libraries[li], steps)


def build_world(
    brain: Brain,
    n_libraries: int,
    seed: int,
    family: str = "known",
    n_functions: int = WORLD_FUNCTIONS,
    config: NetworkConfig | None = None,
) -> World:
    """Invent libraries and projects and let ``brain`` live through them once."""
    rng = random.Random(seed)
    libraries = [make_library(rng, "test", n_functions, family) for _ in range(n_libraries)]
    texts: list[str] = []
    origins: list[Origin] = []
    for li, library in enumerate(libraries):
        texts.append(rule_note(library))
        origins.append((li, "rule"))
        keys = list(library.functions)
        rng.shuffle(keys)
        for key in keys:
            texts.append(function_note(library, key, "signature", rng))
            origins.append((li, key))
    used: set[str] = set()
    names = [invent_name(rng, used, "test") for _ in libraries]
    order = list(range(n_libraries))
    rng.shuffle(order)
    projects = list(zip(names, order, strict=True))
    texts += [project_note(name, libraries[li]) for name, li in projects]
    origins += [(li, "project") for _, li in projects]

    content, addresses = write_notes(brain, texts)
    network = AssociativeNetwork(config or world_network_config())
    current: int | None = None
    for i, (text, (li, kind)) in enumerate(zip(texts, origins, strict=True)):
        network.add(addresses[i], text=text)
        if kind == "project":
            # A new project brings the library it names to mind and is linked to that note.
            network.end_session()
            cue = write_notes(brain, [f"library {libraries[li].name}"])[1]
            network.link(i, int(np.argmax(network.keys[:i] @ cue[0])), 0.9)
            continue
        if li != current:
            network.end_session()
            current = li
        network.experience(i, 0.6)
    return World(brain, libraries, projects, network, content, texts, origins)


def plan_and_code(library: Library, task: Task) -> str:
    """A text answer: the functions in order as a short plan, then the code."""
    names = ", ".join(library.functions[k] for k, _ in task.program)
    return f" {names} = {task.code}\n"


def code_part(text: str) -> str:
    """The code of a plan-and-code answer."""
    return text.split("=", 1)[-1]


def solve_in_text(
    brain: Brain,
    memories: Sequence[Tensor | None],
    tasks: Sequence[Task],
    max_new: int | None = None,
) -> list[str]:
    """Let a brain that writes ordinary code solve ``tasks`` with the recalled vectors."""
    longest = max((len(t.program) for t in tasks), default=3)
    budget = max_new or (64 if longest <= 3 else 24 * longest)
    ids = brain.generate(memories, [prompt_ids(t) for t in tasks], NEWLINE, budget)
    return [code_part(decode(i)) for i in ids]


def passes(library: Library, task: Task, code: str) -> bool:
    """Whether ``code`` gives the right output on every probe input."""
    return execute(library, task, code).passed
