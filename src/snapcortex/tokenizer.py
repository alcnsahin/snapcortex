"""The miniature vocabulary: task words are whole tokens, invented names go by syllables."""

from __future__ import annotations

import re
from collections.abc import Iterable

from .library import OPERATIONS, QUIRK_TEXT, SYLLABLES

_EXTRA_WORDS = {
    *("library", "usage", "rule", "task", "code", "call", "functions", "on", "x", "directly"),
    *("start", "with", "and", "end", "send", "through", "then", "n", "nth", "project", "uses"),
}
_WORDS = {w for op in OPERATIONS.values() for p in op.phrases for w in re.findall(r"[a-z]+", p)} | {
    w for t in QUIRK_TEXT.values() for w in re.findall(r"[a-z]+", t)
}
_PUNCTUATION = [*"()\"',.:\n=", ">>", " "]

VOCABULARY: list[str] = [
    "<pad>",
    "<bos>",
    *_PUNCTUATION,
    *"0123456789",
    *sorted(_WORDS | _EXTRA_WORDS),
    *("~" + s for s in SYLLABLES),
]
INDEX: dict[str, int] = {token: i for i, token in enumerate(VOCABULARY)}
PAD, BOS = 0, 1
NEWLINE = INDEX["\n"]
SYLLABLE_IDS: list[int] = [i for i, t in enumerate(VOCABULARY) if t.startswith("~")]
_TOKEN = re.compile(r"[a-z]+|\d|>>|[()\"',.:\n=]")


def encode(text: str) -> list[int]:
    """Text to token ids. Raises ``KeyError`` for a word that cannot be spelled."""
    ids: list[int] = []
    for token in _TOKEN.findall(text):
        if token in INDEX:
            ids.append(INDEX[token])
        else:
            ids += [INDEX["~" + token[i : i + 3]] for i in range(0, len(token), 3)]
    return ids


def decode(ids: Iterable[int]) -> str:
    """Token ids to code. Spaces are lost, which does not matter to Python."""
    text = "".join(VOCABULARY[i].removeprefix("~") for i in ids)
    return re.sub(r'"(\d+)"', r' "\1" ', text)
