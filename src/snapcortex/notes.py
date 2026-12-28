"""The notes a library can leave behind, as text."""

from __future__ import annotations

import random

from .library import OPERATIONS, QUIRK_TEXT, Library

FORMATS = ("signature", "example", "name")
"""Three ways to write the same function note."""


def rule_note(library: Library) -> str:
    """The library's name, call style and number convention."""
    usage = {
        "func": f"call functions on x {'n x' if library.number_first else 'x n'}",
        "chain": f"start with {library.wrap}(x) end with .{library.out}()",
        "pipe": "send x through >>",
    }[library.style]
    return f"library {library.name}: {usage}. {QUIRK_TEXT[library.quirk]}"


def function_note(
    library: Library, key: str, fmt: str, rng: random.Random, wording: int | None = None
) -> str:
    """What one function does. The library's name is deliberately *not* in the note."""
    which = rng.randint(0, 1) if wording is None else wording
    op = OPERATIONS[key]
    if fmt == "signature":
        return f"{library.signature(key)}: {op.phrases[which].replace('#', 'n')}"
    if fmt == "name":
        return f"{library.functions[key]}: {op.phrases[which].replace('#', 'n')}"
    if fmt == "example":
        n = rng.randint(op.lo, op.hi) if op.takes_number else None
        return f"{op.text(n, which)} = {library.code([(key, n)])}"
    raise ValueError(f"unknown note format: {fmt!r}")


def project_note(project: str, library: Library) -> str:
    """Which library a project uses."""
    return f"project {project} uses library {library.name}"
