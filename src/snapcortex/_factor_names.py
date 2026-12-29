"""Names shared by the programs of Study III-A-3. Free of PyTorch, like its decisions."""

from __future__ import annotations

from typing import Final

from ._transfer_names import CALLS, NUMBER, UPPER

N_FUNC: Final = "N-func"
N_CHAIN: Final = "N-chain"
E_FUNC: Final = "E-func"
E_CHAIN: Final = "E-chain"
N_OLD: Final = "N-old"
SETTINGS = (N_FUNC, N_CHAIN, E_FUNC, E_CHAIN, N_OLD)
"""What two notes disagree about (``N``: the number rule, ``E``: the calls at both ends) and the
form of library they are written in. The first four are the 2x2, the last one is the bridge to
III-A-2-N."""

NEW_FUNCTION, CHAIN, OLD_FUNCTION = "function", "chain", "old function"
FORMS = (NEW_FUNCTION, CHAIN, OLD_FUNCTION)
"""The three ways a library can be written. The last one has no calls at its ends."""
FORM_OF = {
    N_FUNC: NEW_FUNCTION,
    N_CHAIN: CHAIN,
    E_FUNC: NEW_FUNCTION,
    E_CHAIN: CHAIN,
    N_OLD: OLD_FUNCTION,
}
KIND_OF = {N_FUNC: NUMBER, N_CHAIN: NUMBER, E_FUNC: CALLS, E_CHAIN: CALLS, N_OLD: NUMBER}

CONTROL: Final = "control"
ARMS = (*SETTINGS, UPPER, CONTROL)
"""Five gates that see conflicts in one setting only, one that sees all five, one that sees none."""

FORM_ONLY = ((N_FUNC, N_CHAIN), (N_CHAIN, N_FUNC), (E_FUNC, E_CHAIN), (E_CHAIN, E_FUNC))
KIND_ONLY = ((N_FUNC, E_FUNC), (E_FUNC, N_FUNC), (N_CHAIN, E_CHAIN), (E_CHAIN, N_CHAIN))
BOTH = ((N_FUNC, E_CHAIN), (E_CHAIN, N_FUNC), (N_CHAIN, E_FUNC), (E_FUNC, N_CHAIN))
OLD_FAILURE = ((N_OLD, E_CHAIN), (E_CHAIN, N_OLD))
"""What III-A-2-N had tested: kind and form changed together."""
OLD_FORM_ONLY = ((N_OLD, N_CHAIN), (N_CHAIN, N_OLD))
OLD_KIND_ONLY = ((N_CHAIN, E_CHAIN), (E_CHAIN, N_CHAIN))
TRANSITIONS = tuple(dict.fromkeys((*FORM_ONLY, *KIND_ONLY, *BOTH, *OLD_FAILURE, *OLD_FORM_ONLY)))
"""(setting a gate saw conflicts in, setting it is tested in)."""
