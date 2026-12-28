"""Names shared by the programs of the transfer study. Free of PyTorch, like the decisions."""

from __future__ import annotations

from typing import Final

NUMBER, CALLS = "number rule", "start/end call"
KINDS = (NUMBER, CALLS)
NAMES: Final = "function name"
"""The kind of conflict that is out of scope."""
OTHER = {NUMBER: CALLS, CALLS: NUMBER}
"""Held-out kind -> the only real kind the arms may see in training."""
ORIGINS = ("foreign", "outdated")
DECIDABLE, NO_SOURCE, EQUAL = "decidable", "no source", "equal sources"
CELLS = (DECIDABLE, NO_SOURCE, EQUAL)
UNDECIDABLE = (NO_SOURCE, EQUAL)

UPPER = "upper bound"
ARMS = ("G1", "G2", "G3", "G4")
"""G1 sees no conflict, G2 the other kind, G3 half of those and artificial ones for the rest, G4
the same half and conflict-free twins for the rest."""

GROUPS = (
    "undecidable",
    "decidable but hard",
    "sources support the wrong note",
    "easy",
)
"""How well the visible sources support the right note; reported, never part of a decision."""

CUT = 0.5
"""The gate refuses if its score is above this. Nothing is tuned on any question."""
REFUSAL_RULE = f"refuse if the score is above {CUT}"
