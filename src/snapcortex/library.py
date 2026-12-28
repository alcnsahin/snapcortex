"""Invented libraries: small, working Python APIs that no model can have seen before.

Every library is real, executable Python, but its names, call style and argument convention are
random. The only way to write correct code for one is to use the notes given at that moment, which
makes the libraries a clean test of *using* knowledge rather than remembering it.
"""

from __future__ import annotations

import ast
import hashlib
import random
import warnings
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import accumulate, pairwise
from typing import Any, Literal

Program = list[tuple[str, int | None]]
"""A task's meaning: operation keys in order, each with its number (or ``None``)."""

Split = Literal["train", "test"]
Outcome = Literal["passed", "wrong", "name", "call", "syntax"]


# --- Operations ----------------------------------------------------------------------------------
@dataclass(frozen=True)
class Operation:
    """One list operation: how it is described in words and what it does."""

    key: str
    takes_number: bool
    phrases: tuple[str, ...]
    fn: Callable[..., list[int]]
    lo: int = 1
    hi: int = 5

    def text(self, number: int | None, which: int = 0) -> str:
        """The operation in words, with ``number`` filled in."""
        return self.phrases[which % len(self.phrases)].replace("#", str(number))


def _dedupe(x: Iterable[int]) -> list[int]:
    return list(dict.fromkeys(x))


OPERATIONS: dict[str, Operation] = {
    op.key: op
    for op in [
        Operation(
            "add",
            True,
            ("add # to every item", "increase every item by #"),
            lambda x, n: [v + n for v in x],
            1,
            8,
        ),
        Operation(
            "mul",
            True,
            ("multiply every item by #", "scale every item by #"),
            lambda x, n: [v * n for v in x],
            2,
            5,
        ),
        Operation(
            "take",
            True,
            ("keep the first # items", "take # items from the start"),
            lambda x, n: x[:n],
            2,
            5,
        ),
        Operation(
            "drop",
            True,
            ("remove the first # items", "skip # items from the start"),
            lambda x, n: x[n:],
            1,
            3,
        ),
        Operation(
            "last",
            True,
            ("keep the last # items", "take # items from the end"),
            lambda x, n: x[-n:],
            2,
            5,
        ),
        Operation(
            "gt",
            True,
            ("keep items greater than #", "remove items up to #"),
            lambda x, n: [v for v in x if v > n],
            1,
            6,
        ),
        Operation(
            "lt",
            True,
            ("keep items less than #", "remove items from # up"),
            lambda x, n: [v for v in x if v < n],
            4,
            8,
        ),
        Operation(
            "rot",
            True,
            ("rotate left by #", "move the first # items to the end"),
            lambda x, n: x[n % len(x) :] + x[: n % len(x)] if x else [],
            1,
            4,
        ),
        Operation(
            "step",
            True,
            ("keep every #th item", "take one item in every #"),
            lambda x, n: x[::n],
            2,
            3,
        ),
        Operation(
            "cap",
            True,
            ("limit every item to at most #", "replace items above # with #"),
            lambda x, n: [min(v, n) for v in x],
            3,
            8,
        ),
        Operation(
            "mod",
            True,
            ("replace every item with its remainder by #", "take every item modulo #"),
            lambda x, n: [v % n for v in x],
            2,
            7,
        ),
        Operation("rev", False, ("reverse the order", "turn the list around"), lambda x: x[::-1]),
        Operation(
            "sort",
            False,
            ("sort from small to large", "put in ascending order"),
            lambda x: sorted(x),
        ),
        Operation(
            "sortd",
            False,
            ("sort from large to small", "put in descending order"),
            lambda x: sorted(x, reverse=True),
        ),
        Operation("uniq", False, ("remove duplicates", "keep one copy of each item"), _dedupe),
        Operation(
            "cum",
            False,
            ("replace with running totals", "make a cumulative sum"),
            lambda x: list(accumulate(x)),
        ),
        Operation(
            "neg",
            False,
            ("flip the sign of every item", "negate every item"),
            lambda x: [-v for v in x],
        ),
        Operation(
            "sq",
            False,
            ("square every item", "multiply every item by itself"),
            lambda x: [v * v for v in x],
        ),
        Operation(
            "even",
            False,
            ("keep only even items", "remove odd items"),
            lambda x: [v for v in x if v % 2 == 0],
        ),
        Operation(
            "diff",
            False,
            ("replace with differences between neighbours", "subtract each item from the next"),
            lambda x: [b - a for a, b in pairwise(x)],
        ),
    ]
}


# --- Invented names ------------------------------------------------------------------------------
_ONSETS, _VOWELS, _CODAS = "bdfgklmprstvz", "aeiou", "klmnprsz"
_TASK_WORDS = {w for op in OPERATIONS.values() for p in op.phrases for w in p.split()}
SYLLABLES: list[str] = [
    s
    for s in sorted(
        {
            c + v + _CODAS[(i * 3 + j * 5) % 8]
            for i, c in enumerate(_ONSETS)
            for j, v in enumerate(_VOWELS)
        }
    )
    if s not in _TASK_WORDS and s not in ("for", "let", "del")
]


def is_test_name(name: str) -> bool:
    """One fifth of all names is reserved for exams and never appears in training."""
    return hashlib.sha1(name.encode(), usedforsecurity=False).digest()[0] < 51


def invent_name(rng: random.Random, used: set[str], split: Split) -> str:
    """Draw an unused two-syllable name from the given split and add it to ``used``."""
    while True:
        name = rng.choice(SYLLABLES) + rng.choice(SYLLABLES)
        if name not in used and is_test_name(name) == (split == "test"):
            used.add(name)
            return name


# --- Libraries -----------------------------------------------------------------------------------
STYLES = ("func", "chain", "pipe")
"""Call styles: ``f(x, 3)``, ``wrap(x).f(3).out()`` and ``x >> f(3)``."""

QUIRKS = ("plain", "plus1", "text")
QUIRK_TEXT = {
    "plain": "numbers are passed as they are",
    "plus1": "numbers are passed one larger than meant",
    "text": "numbers are passed as text in quotes",
}


@dataclass
class Library:
    """An invented API: a call style, a number convention and names for its operations."""

    name: str
    style: str
    number_first: bool
    quirk: str
    functions: dict[str, str]
    """Operation key -> the function's name in this library."""
    wrap: str = ""
    """``chain`` style only: the call that starts an expression."""
    out: str = ""
    """``chain`` style only: the call that ends an expression."""
    _namespace: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)

    def __getstate__(self) -> dict[str, Any]:
        # The namespace holds closures; it is rebuilt on demand.
        return self.__dict__ | {"_namespace": {}}

    # Writing code
    def argument(self, number: int) -> str:
        """``number`` spelled the way this library wants it."""
        return {"plain": str(number), "plus1": str(number + 1), "text": f'"{number}"'}[self.quirk]

    def code(self, program: Program) -> str:
        """The correct expression for ``program``."""
        if self.style == "func":
            expression = "x"
            for key, n in program:
                f = self.functions[key]
                if n is None:
                    expression = f"{f}({expression})"
                elif self.number_first:
                    expression = f"{f}({self.argument(n)}, {expression})"
                else:
                    expression = f"{f}({expression}, {self.argument(n)})"
            return expression
        calls = [
            f"{self.functions[key]}({'' if n is None else self.argument(n)})" for key, n in program
        ]
        if self.style == "chain":
            return f"{self.wrap}(x)" + "".join(f".{c}" for c in calls) + f".{self.out}()"
        return "x" + "".join(f" >> {c}" for c in calls)

    def signature(self, key: str) -> str:
        """How one function is called, for example ``bimroz(x, n)``."""
        f, takes_number = self.functions[key], OPERATIONS[key].takes_number
        if self.style == "func":
            if not takes_number:
                return f"{f}(x)"
            return f"{f}({'n, x' if self.number_first else 'x, n'})"
        argument = "n" if takes_number else ""
        return f".{f}({argument})" if self.style == "chain" else f">> {f}({argument})"

    # Running code
    def _meant(self, value: Any) -> int:
        """Undo the number convention, or raise ``TypeError`` as a real library would."""
        if self.quirk == "text":
            if not isinstance(value, str):
                raise TypeError("text expected")
            return int(value)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError("number expected")
        return value - 1 if self.quirk == "plus1" else value

    def _apply(self, key: str, x: Any, args: tuple[Any, ...]) -> list[int]:
        op = OPERATIONS[key]
        if not isinstance(x, list):
            raise TypeError("list expected")
        if len(args) != int(op.takes_number):
            raise TypeError("wrong number of arguments")
        return op.fn(x, self._meant(args[0])) if op.takes_number else op.fn(x)

    def namespace(self) -> dict[str, Any]:
        """The library's callables by name; built once and cached."""
        if not self._namespace:
            build = {"func": self._functions, "chain": self._chain, "pipe": self._pipe}
            self._namespace = build[self.style]()
        return self._namespace

    def _functions(self) -> dict[str, Any]:
        def make(key: str) -> Callable[..., list[int]]:
            def call(*args: Any) -> list[int]:
                if len(args) != 1 + int(OPERATIONS[key].takes_number):
                    raise TypeError("wrong number of arguments")
                if len(args) == 1:
                    return self._apply(key, args[0], ())
                n, x = args if self.number_first else args[::-1]
                return self._apply(key, x, (n,))

            return call

        return {name: make(key) for key, name in self.functions.items()}

    def _chain(self) -> dict[str, Any]:
        library = self

        class Box:
            def __init__(self, x: Any) -> None:
                self._x = x

        def make(key: str) -> Callable[..., Box]:
            return lambda box, *args: Box(library._apply(key, box._x, args))

        for key, name in self.functions.items():
            setattr(Box, name, make(key))
        setattr(Box, self.out, lambda box: box._x)
        return {self.wrap: Box}

    def _pipe(self) -> dict[str, Any]:
        library = self

        class Stage:
            def __init__(self, key: str, args: tuple[Any, ...]) -> None:
                self.key, self.args = key, args

            def __rrshift__(self, x: Any) -> list[int]:
                return library._apply(self.key, x, self.args)

        def make(key: str) -> Callable[..., Stage]:
            return lambda *args: Stage(key, args)

        return {name: make(key) for key, name in self.functions.items()}


HELD_OUT = ("func", True, "text")
"""A combination of known traits that training never shows (family ``combo``)."""


def make_library(
    rng: random.Random, split: Split = "train", size: int = 10, family: str = "known"
) -> Library:
    """Invent a library with ``size`` functions.

    ``family`` chooses how far it is from training: ``known`` uses the trained styles, ``combo`` a
    combination of known traits that was held out, ``pipe`` a notation that was never shown.
    """
    used: set[str] = set()
    if family == "pipe":
        style, number_first, quirk = "pipe", False, rng.choice(QUIRKS)
    elif family == "combo":
        style, number_first, quirk = HELD_OUT
    elif family == "known":
        while True:
            style, number_first, quirk = (
                rng.choice(STYLES[:2]),
                rng.random() < 0.5,
                rng.choice(QUIRKS),
            )
            if style == "chain":
                number_first = False
            if (style, number_first, quirk) != HELD_OUT:
                break
    else:
        raise ValueError(f"unknown library family: {family!r}")
    keys = rng.sample(sorted(OPERATIONS), size)
    name = invent_name(rng, used, split)
    functions = {k: invent_name(rng, used, split) for k in keys}
    wrap, out = invent_name(rng, used, split), invent_name(rng, used, split)
    return Library(name, style, number_first, quirk, functions, wrap, out)


# --- Tasks ---------------------------------------------------------------------------------------
STEP_SEPARATOR = ", then "


@dataclass
class Task:
    """A request in words, its meaning and one correct solution."""

    program: Program
    text: str
    code: str


def run_reference(program: Program, x: list[int]) -> list[int]:
    """What the task is meant to compute, independent of any library."""
    for key, n in program:
        x = OPERATIONS[key].fn(x) if n is None else OPERATIONS[key].fn(x, n)
    return x


def _probe_inputs(seed: int = 7, count: int = 6) -> list[list[int]]:
    r = random.Random(seed)
    return [[r.randint(0, 9) for _ in range(r.randint(7, 11))] for _ in range(count)]


PROBES = _probe_inputs()
"""Inputs every answer is run on; an answer passes when all six outputs are right."""


def make_task(rng: random.Random, library: Library, length: int | None = None) -> Task:
    """Draw a task that ``library`` can solve and whose output is not trivial."""
    keys = list(library.functions)
    program: Program = []
    for _ in range(200):
        steps = length or rng.choice((1, 2, 2, 3, 3))
        program = []
        for key in rng.sample(keys, steps):
            op = OPERATIONS[key]
            program.append((key, rng.randint(op.lo, op.hi) if op.takes_number else None))
        outputs = [run_reference(program, list(x)) for x in PROBES]
        if sum(map(bool, outputs)) >= 4 and outputs != PROBES:
            break
    text = STEP_SEPARATOR.join(OPERATIONS[k].text(n, rng.randint(0, 1)) for k, n in program)
    return Task(program, text, library.code(program))


def cues(text: str) -> list[str]:
    """Split a task into its steps; each step is one cue for recall."""
    return text.split(STEP_SEPARATOR)


def prompt(task: Task) -> str:
    """The text a brain reads before it writes code."""
    return f"task: {task.text}\ncode:"


# --- Running an answer ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Result:
    """What a programmer would see after running an answer. Never contains the solution."""

    outcome: Outcome
    message: str = ""
    name: str | None = None
    """For ``name`` outcomes: the name that does not exist."""

    @property
    def passed(self) -> bool:
        """Whether every output was right."""
        return self.outcome == "passed"


_ALLOWED_NODES = (
    ast.Expression,
    ast.Call,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Attribute,
    ast.BinOp,
    ast.RShift,
)
_MAX_LENGTH = 600


def _parse(code: str) -> ast.Expression | None:
    """Parse an answer if it only calls names with positional arguments, else ``None``."""
    if not 0 < len(code) <= _MAX_LENGTH:
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # odd but valid answers are not worth a warning
            tree = ast.parse(code, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    for node in ast.walk(tree):
        if (
            not isinstance(node, _ALLOWED_NODES)
            or (isinstance(node, ast.Call) and node.keywords)
            or (isinstance(node, ast.Constant) and not isinstance(node.value, int | str))
            or (isinstance(node, ast.Attribute) and node.attr.startswith("_"))
        ):
            return None
    return tree


def execute(library: Library, task: Task, code: str) -> Result:
    """Run an answer on every probe input and report the first problem.

    Only a small expression grammar is accepted, and only the library's own names are reachable.
    That is enough for answers written by the miniature brain; it is not a general sandbox, so do
    not feed it hostile code.
    """
    tree = _parse(code.strip())
    if tree is None:
        return Result("syntax", "SyntaxError: invalid syntax")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compiled = compile(tree, "<answer>", "eval")
    scope = {"__builtins__": {}, **library.namespace()}
    for i, x in enumerate(PROBES):
        try:
            got = eval(compiled, scope, {"x": list(x)})
        except (NameError, AttributeError) as e:
            return Result("name", f"{type(e).__name__}: {e}", getattr(e, "name", None))
        except Exception as e:
            return Result("call", f"{type(e).__name__}: {e}")
        if got != run_reference(task.program, list(x)):
            return Result("wrong", f"AssertionError: test {i + 1} failed")
    return Result("passed")
