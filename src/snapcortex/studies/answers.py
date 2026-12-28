"""Recorded exam answers as compact tables.

One table holds one row per question and condition. Text columns are stored as small integers with
a list of names, so that millions of answers fit in a few megabytes and load without PyTorch.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

Mask = NDArray[np.bool_]
TopicRates = dict[str, float]
"""Topic -> percentage."""


class AnswerTable:
    """Columns of equal length plus a ``head`` with facts about the run."""

    def __init__(
        self,
        head: dict[str, Any],
        columns: dict[str, NDArray[Any]],
        names: dict[str, list[str]],
    ) -> None:
        self.head, self.columns, self.names = head, columns, names

    def __len__(self) -> int:
        return len(next(iter(self.columns.values())))

    @classmethod
    def from_rows(
        cls, head: dict[str, Any], rows: Iterable[Mapping[str, Any]], keys: Sequence[str]
    ) -> AnswerTable:
        """Build a table from dictionaries. Strings become named codes, ``None`` becomes ''."""
        collected: dict[str, list[Any]] = {k: [] for k in keys}
        for row in rows:
            for k in keys:
                collected[k].append(row[k])
        columns, names = {}, {}
        for k, values in collected.items():
            if any(isinstance(v, str) or v is None for v in values):
                texts = ["" if v is None else str(v) for v in values]
                names[k] = list(dict.fromkeys(texts))
                place = {t: i for i, t in enumerate(names[k])}
                codes = np.array([place[t] for t in texts])
                columns[k] = codes.astype(np.min_scalar_type(max(0, len(names[k]) - 1)))
            elif all(isinstance(v, bool) for v in values):
                columns[k] = np.array(values, bool)
            elif any(isinstance(v, float) for v in values):
                columns[k] = np.array(values, np.float32)
            else:
                columns[k] = np.array(values, np.min_scalar_type(max(values, default=0)))
        return cls(head, columns, names)

    def save(self, path: str | Path) -> None:
        """Write a compressed ``.npz`` file that needs no pickling to read."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        meta = json.dumps({"head": self.head, "names": self.names}, ensure_ascii=False)
        # Column-wise storage of repetitive small integers compresses very well.
        np.savez_compressed(path, meta=np.array(meta), **self.columns)  # type: ignore[arg-type]

    @classmethod
    def load(cls, path: str | Path) -> AnswerTable:
        """Read a table written by :meth:`save`."""
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta"]))
            columns = {k: z[k] for k in z.files if k != "meta"}
        return cls(meta["head"], columns, meta["names"])

    def where(self, **wanted: Any) -> Mask:
        """Rows in which every given column has the given value."""
        mask = np.ones(len(self), bool)
        for k, v in wanted.items():
            if k in self.names:
                text = "" if v is None else str(v)
                if text not in self.names[k]:
                    return np.zeros(len(self), bool)
                mask &= self.columns[k] == self.names[k].index(text)
            else:
                mask &= self.columns[k] == v
        return mask

    def distinct(self, *keys: str) -> list[tuple[Any, ...]]:
        """Distinct combinations of columns, in order of first appearance."""
        stacked = np.stack([self.columns[k].astype(np.int64) for k in keys], 1)
        _, first = np.unique(stacked, axis=0, return_index=True)
        return [
            tuple(
                self.names[k][v] if k in self.names else v for k, v in zip(keys, row, strict=True)
            )
            for row in stacked[np.sort(first)].tolist()
        ]

    def rate(self, mask: Mask, hit: Mask) -> float | None:
        """Percentage of the rows in ``mask`` for which ``hit`` holds, to one decimal."""
        return percent(hit[mask])

    def by_topic(self, mask: Mask, hit: NDArray[Any]) -> TopicRates:
        """The same percentage for each topic, unrounded."""
        topics, inverse = np.unique(self.columns["topic"][mask], return_inverse=True)
        total = np.bincount(inverse)
        won = np.bincount(inverse, weights=hit[mask].astype(float))
        label = self.names.get("topic")
        return {
            label[t] if label else str(t): 100 * float(w / n)
            for t, w, n in zip(topics.tolist(), won, total, strict=True)
        }


def percent(values: NDArray[Any]) -> float | None:
    """Mean of booleans in percent, to one decimal; ``None`` for no values."""
    return round(100 * float(np.mean(values)), 1) if len(values) else None
