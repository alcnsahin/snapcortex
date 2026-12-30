"""Labels that are part of the random seeds of the published experiments.

The experiments were first run in a research repository whose labels were Turkish, and some of
those labels were used as random seeds. A different spelling draws different tasks, so the original
strings are kept here, byte for byte, and nowhere else. Everything a reader or a caller sees uses
the English names; these strings only ever reach ``random.Random``.
"""

from __future__ import annotations

from typing import Final

#: English kind of a conflict task -> the label that seeds its random stream.
CONFLICT_KIND: Final[dict[str, str]] = {
    "clean": "temiz",
    "missing": "eksik",
    "function-resolvable": "işlev çözülür",
    "function-unresolvable": "işlev çözülmez",
    "rule-resolvable": "kural çözülür",
    "rule-unresolvable": "kural çözülmez",
    "rule-irrelevant": "kural fark etmez",
}

#: English kind of a gate question -> the label that seeds its masking.
GATE_KIND: Final[dict[str, str]] = {
    "clean": "temiz",
    "surplus": "fazla",
    "missing": "eksik",
    "resolvable rule": "çözülür kural",
    "resolvable function": "çözülür işlev",
    "foreign rule": "yabancı kural",
    "foreign function": "yabancı işlev",
    "outdated rule": "eski kural",
    "outdated function": "eski işlev",
    "natural": "doğal",
}

#: English name of a source level in the natural exam -> the label that seeds its masking.
SOURCE_LEVEL: Final[dict[str, str]] = {
    "complete": "tam",
    "10%": "%10",
    "25%": "%25",
    "50%": "%50",
    "no records": "sicil yok",
    "none": "hiç",
}

SHARED: Final = "ortak"
KIND: Final = "tür"
EXAM: Final = "sınav"
STEP: Final = "adım"
SQUEEZE: Final = "sıkıştırma"
ALONE: Final = "tek başına"
NATURAL: Final = "doğal"
HISTORY: Final = "geçmiş"
PACK_HISTORY: Final = "paket-geçmişi"
GATE: Final = "kapıcı"
RANDOM_GATE: Final = "rastgele"
SHARE: Final = "pay"
MASKING: Final = "silme"
CALIBRATION: Final = "ayar"
IDENTITY: Final = "kimlik"


def topic(name: object) -> object:
    """A topic as it appears in seeds: numbers as they are, packs under their original name."""
    return name.replace("topic", "konu") if isinstance(name, str) else name


#: Stream of the natural questions in each gate study.
NATURAL_STREAM: Final[dict[str, str]] = {
    "III-A-1.0": "sınav",
    "III-A-1.1": "sınav-1.1",
    "III-A-2-N-1.0": "sınav-2N",
}

#: Version of protocol III-A-2-N -> the label that seeds its exam topics.
TRANSFER_EXAM: Final[dict[str, str]] = {
    "0.2": "doğrulama",
    "0.3": "doğrulama-0.3",
    "1.0": "sınav",
}
TRANSFER_HISTORY: Final = "sınav-2"
TRANSFER_SQUEEZE: Final = "sıkma"
DIRECTIONS: Final = "yön"
FACTOR_STREAM: Final = "akış"

#: Version of protocol III-A-3 -> the label that seeds its exam topics.
FACTOR_EXAM: Final[dict[str, str]] = {
    "0.2": "dogrula",
    "1.0": "ilk",
    "1.0-replication": "tekrar",
    "III-B-0.2": "B-ön",
}
"""The last one belongs to Study III-B, which asks its questions in the settings of III-A-3."""

#: Setting of III-A-3 -> the label that seeds the notebook and the hints learned in it (III-B).
LESSON: Final[dict[str, str]] = {
    "N-func": "Sİ",
    "N-chain": "SZ",
    "E-func": "Bİ",
    "E-chain": "BZ",
}
NOTEBOOK_TOPICS: Final = "ders"


def notebook_topic(seed: int, number: int) -> str:
    """Label of a topic in which III-B collects a gate's mistakes."""
    return f"B-{NOTEBOOK_TOPICS}-{seed}-{number}"


def notebook_draw(seed: int, lesson: str) -> str:
    """Which questions of a kind go into the notebook."""
    return f"III-B-defter-{seed}-{LESSON[lesson]}"


def hint_directions(seed: int) -> str:
    """How the gate's 128 directions are split between the two writings of a hint."""
    return f"III-B-yön-{seed}"


def hint_batch(seed: int, lesson: str, step: int) -> str:
    """The questions of one training step of a hint."""
    return f"III-B-ipucu-{seed}-{LESSON[lesson]}-{step}"


def hint_squeeze(seed: int, lesson: str, step: int) -> str:
    """The compression of the notes in that step."""
    return f"III-B-{TRANSFER_SQUEEZE}-ipucu-{LESSON[lesson]}-{seed}-{step}"


def transfer_topic(version: str, number: int) -> str:
    """Label of an exam topic of III-A-2-N."""
    return f"2N-{TRANSFER_EXAM[version]}-{EXAM}-{number}"


def factor_topic(version: str, number: int) -> str:
    """Label of an exam topic of III-A-3, or of III-B, which shares its settings."""
    return f"3-{FACTOR_EXAM[version]}-{EXAM}-{number}"
