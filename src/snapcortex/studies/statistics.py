"""Intervals and verdicts shared by all decision programs.

A result varies for two reasons: which topics were drawn and which random seed trained the model.
:func:`span` computes an interval for each and reports the wider one. A criterion is read from the
single seeds, never from an average that could hide one failing.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .answers import TopicRates

STUDENT_T = {2: 12.706, 3: 4.303, 4: 3.182, 8: 2.365}
"""Two-sided 95% critical values by number of seeds."""

BySeed = dict[int, TopicRates]
Conclusion = Literal["supported", "not supported", "inconclusive"]


@dataclass(frozen=True)
class Span:
    """A mean over seeds and topics with its 95% interval and the value of every seed."""

    mean: float
    low: float
    high: float
    seeds: list[float]

    @property
    def worst(self) -> float:
        """The lowest seed."""
        return min(self.seeds)

    @property
    def largest(self) -> float:
        """The highest seed."""
        return max(self.seeds)

    def as_json(self) -> dict[str, Any]:
        """The span as it appears in result files."""
        return {"mean": self.mean, "95%": [self.low, self.high], "seeds": self.seeds}


def _topic_order(topics: set[str]) -> list[str]:
    return sorted(topics, key=lambda t: (0, int(t), "") if t.isdigit() else (1, 0, t))


def span(table: BySeed) -> Span:
    """Interval over seeds (Student's t) and over topics (bootstrap); the wider one is kept."""
    topics = _topic_order(set.intersection(*(set(v) for v in table.values())))
    x = np.array([[table[s][t] for t in topics] for s in sorted(table)])
    per_seed, mean = x.mean(1), float(x.mean())
    half = 0.0
    if len(per_seed) > 1:
        t = STUDENT_T.get(len(per_seed), 2.0)
        half = float(t * per_seed.std(ddof=1) / len(per_seed) ** 0.5)
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(topics), (10000, len(topics)))
    low, high = np.percentile(x.mean(0)[draws].mean(1), (2.5, 97.5))
    if 2 * half > high - low:
        low, high = mean - half, mean + half
    seeds = [round(float(v), 1) for v in per_seed]
    return Span(round(mean, 1), round(float(low), 1), round(float(high), 1), seeds)


def difference(a: BySeed, b: BySeed) -> BySeed:
    """``a - b`` for each seed and topic."""
    return {s: {t: a[s][t] - b[s][t] for t in a[s] if t in b[s]} for s in a}


def average(tables: Sequence[BySeed]) -> BySeed:
    """Mean of several tables for each seed and topic they share."""
    out: BySeed = {}
    for s in tables[0]:
        shared = set.intersection(*(set(t[s]) for t in tables))
        out[s] = {t: float(np.mean([x[s][t] for x in tables])) for t in shared}
    return out


def common_topics(table: BySeed) -> BySeed:
    """Only the topics that every seed has."""
    shared = set.intersection(*(set(v) for v in table.values()))
    return {s: {t: v[t] for t in shared} for s, v in table.items()}


def conclude(yes: bool, no: bool) -> Conclusion:
    """Turn the two pre-registered conditions into a conclusion."""
    return "supported" if yes else "not supported" if no else "inconclusive"


def to_json(value: Any) -> Any:
    """Make nested results serialisable."""
    if isinstance(value, Span):
        return value.as_json()
    if isinstance(value, Mapping):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
