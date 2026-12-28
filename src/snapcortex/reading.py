"""Reading an answer back: which of two conflicting notes did the written code follow?"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from typing import Any, Literal

from .conflicts import Note, makes_no_difference, needed_traits, rule
from .library import Library, Program, Task

Choice = Literal["right", "rival", "mixed"]


def _only(values: Iterable[Any]) -> Any:
    """The single distinct value, or ``None``."""
    found = set(values)
    return found.pop() if len(found) == 1 else None


def read_traits(code: str, program: Program, names: Sequence[str]) -> dict[str, Any]:
    """Style, order, wrap, out and number convention that ``code`` uses.

    ``names`` are the functions of the steps. A trait that differs between steps or cannot be read
    is ``None``.
    """
    dotted = set(re.findall(r"\.(\w+)\(", code))
    bare = set(re.findall(r"(?<![.\w])([A-Za-z]\w*)\(", code))
    styles = ["chain"] * any(n in dotted for n in names) + ["func"] * any(n in bare for n in names)
    traits: dict[str, Any] = {
        "style": _only(styles),
        "wrap": _only(bare - set(names)),
        "out": _only(dotted - set(names)),
    }
    front = bool(re.search(r'\(\s*"?\d+"?\s*,', code))
    back = bool(re.search(r',\s*"?\d+"?\s*\)', code))
    traits["order"] = None if front == back else front
    numbers = re.findall(r'"?\d+"?', code)
    meant = sorted(n for _, n in program if n is not None)
    traits["quirk"] = None
    if len({x.startswith('"') for x in numbers}) == 1 and len(numbers) == len(meant):
        got = sorted(int(x.strip('"')) for x in numbers)
        if numbers[0].startswith('"'):
            traits["quirk"] = "text" if got == meant else None
        elif got == meant:
            traits["quirk"] = "plain"
        elif got == [n + 1 for n in meant]:
            traits["quirk"] = "plus1"
    return traits


def followed(rival: Note | None, library: Library, task: Task, code: str) -> Choice | None:
    """Which side of the conflict ``code`` follows; ``None`` if there was nothing to choose."""
    if rival is None or makes_no_difference(rival, library, task):
        return None
    if rival.key != "rule":
        ours, theirs = library.functions[rival.key], rival.library.functions[rival.key]
        a, b = (re.search(rf"\b{name}\b", code) is not None for name in (ours, theirs))
        return "right" if a and not b else "rival" if b and not a else "mixed"
    program = task.program
    names = [library.functions[k] for k, _ in program]
    read = read_traits(code, program, names)
    mine: dict[str, Any] = dict(rule(library).traits)
    other: dict[str, Any] = dict(rival.traits)
    if library.style != rival.library.style:
        keys = ["style"]
        if library.quirk != rival.library.quirk and any(n is not None for _, n in program):
            keys.append("quirk")
    else:
        keys = [k for k in needed_traits(library.style, program) if mine[k] != other[k]]
    sides = {
        "right" if read[k] == mine[k] else "rival" if read[k] == other[k] else "mixed" for k in keys
    }
    side = _only(sides)
    return side if side is not None else "mixed"
