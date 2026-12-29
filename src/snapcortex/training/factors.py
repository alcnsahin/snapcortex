"""Training the seven gates of a seed of III-A-3.

The steps are those of :mod:`snapcortex.training.transfer`: earn the records once, check, train.

    python -m snapcortex.training.factors records 98 records.json --coder c1_2.safetensors
    python -m snapcortex.training.factors check   98 leakage.json --records records.json
    python -m snapcortex.training.factors train   98 gates/       --records records.json

The coder is the C1 coder of the seed modulo 8. ``check`` also makes sure that the settings are
equal in everything but what clashes and the form, and that no name or task of the exam occurs in
training. ``train`` repeats the leakage check for each arm and refuses to start if it finds
anything. ``--only E-chain`` trains a single gate.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .. import _seeds
from .._factor_names import ARMS
from ..brain import Brain
from ..codec import Codecs
from ..coder import AbstainingCoder
from ..factors import (
    SettingPools,
    SettingQuestion,
    build_settings,
    differences,
    draw_setting,
    names_and_tasks,
    setting_cell,
    setting_questions,
    together,
)
from ..gate import Reader, Topic, attach_records, earn_records
from ..studies.factors_leakage import audit, check
from ..transfer import TRANSFER_LEVELS, Drawn, TransferGate
from ..weights import load_abstaining, load_brain, load_codecs, save_weights
from .common import quiet_cpu
from .gate import BATCH
from .transfer import STEPS, Records, fit, load_records, save_records

PARTS, TOPICS_PER_PART, TASKS_PER_TOPIC = 4, 30, 36
EXAM_TOPICS, EXAM_TASKS = 48, 20
"""48 topics with 20 tasks: 960 per setting, origin and source condition."""


# --- Questions and records -----------------------------------------------------------------------
def training_topics(
    seed: int, parts: int = PARTS, per_part: int = TOPICS_PER_PART, tasks: int = TASKS_PER_TOPIC
) -> list[Topic]:
    """The training topics of a seed, dealt to four parts in turn. Their order matters."""
    numbers = [part + parts * i for part in range(parts) for i in range(per_part)]
    steps = (2, 3, 3, 3, 4, 5)
    return [build_settings(f"3-{seed}-{n}", n, "train", tasks, steps, True) for n in numbers]


def exam_topics(
    version: str = "1.0", topics: int = EXAM_TOPICS, tasks: int = EXAM_TASKS
) -> list[Topic]:
    """The topics of an exam. All seeds of a version share them."""
    labels = [_seeds.factor_topic(version, n) for n in range(topics)]
    return [build_settings(label, n, "test", tasks) for n, label in enumerate(labels)]


def earn_setting_records(
    coder: AbstainingCoder, reader: Reader, topics: Sequence[Topic], stream: str
) -> Records:
    """Let the coder use every note in 12 real tasks, in the chain form it was trained in.

    One record per note is stored for each question, because all its settings share it.
    """
    out: Records = []
    for topic in topics:
        records, _ = earn_records(coder, reader, topic, stream, TRANSFER_LEVELS)
        firsts = [group[0] for group in together(setting_questions(topic))]
        attach_records(firsts, records)
        out.append([q.records for q in firsts])
    return out


def with_setting_records(topics: Sequence[Topic], records: Records) -> list[SettingQuestion]:
    """All questions with their records and the cell that follows from them."""
    out: list[SettingQuestion] = []
    for topic, stored in zip(topics, records, strict=True):
        groups = together(setting_questions(topic))
        for group, row in zip(groups, stored, strict=True):
            if [r is None for r in row] != [u is None for u in group[0].uses]:
                raise ValueError("these records belong to other questions")
            shared = [None if r is None else (r[0], r[1]) for r in row]
            for q in group:
                q.records = shared
                q.cell = setting_cell(q) if q is group[0] else group[0].cell
            out += group
    return out


# --- Checks and training -------------------------------------------------------------------------
def check_everything(topics: Sequence[Topic], records: Records, seed: int, questions: int) -> Any:
    """What must be nothing before training starts, and the audits of all seven streams."""
    ours = with_setting_records(topics, records)
    names, tasks = names_and_tasks(ours)
    shared = {}
    for version in _seeds.FACTOR_EXAM:
        exam = names_and_tasks(q for t in exam_topics(version) for q in t.questions)
        shared[version] = {"names": len(names & exam[0]), "tasks": len(tasks & exam[1])}
    return {
        "settings differ in": differences(ours),
        "shared with the exam": shared,
        **check(SettingPools(ours), seed, questions),
    }


def train(
    brain: Brain,
    codecs: Codecs,
    pools: SettingPools,
    seed: int,
    arm: str,
    steps: int = STEPS,
) -> tuple[TransferGate, dict[str, Any]]:
    """Train one gate; returns it with the audit of its stream."""
    checked = audit(pools, seed, arm, steps * BATCH)
    if checked["leakage"]:
        raise ValueError(f"{checked['leakage']} questions of {arm} show what they must not show")

    def stream(position: int) -> Drawn:
        return Drawn(*draw_setting(pools, seed, arm, position))

    return fit(brain, codecs, stream, seed, steps), checked


def gate_file(arm: str, seed: int) -> str:
    """File name of a gate, for example ``N-func_98.safetensors``."""
    return f"{arm.replace(' ', '-')}_{seed}.safetensors"


def main() -> None:
    """Command line."""
    names = {arm.replace(" ", "-"): arm for arm in ARMS}
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("what", choices=("records", "check", "train"))
    p.add_argument("seed", type=int)
    p.add_argument("out", type=Path)
    p.add_argument("--coder", help="records: the C1 coder of the seed modulo 8")
    p.add_argument("--records", help="check, train: file made by the first step")
    p.add_argument("--only", choices=list(names), help="train: a single gate")
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--steps", type=int, default=STEPS)
    a = p.parse_args()
    quiet_cpu()
    w: Path = a.weights
    topics = training_topics(a.seed)
    if a.what == "check":
        if a.records is None:
            p.error("check needs --records")
        stored = load_records(a.records, a.seed)["records"]
        result = check_everything(topics, stored, a.seed, a.steps * BATCH)
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in result.items() if k != "streams"}, indent=1))
        return
    brain = load_brain(w / "brain.safetensors")
    codecs = load_codecs(w / "codec-linear.safetensors", w / "codec-short.safetensors")
    if a.what == "records":
        if a.coder is None:
            p.error("records needs --coder")
        coder = load_abstaining(a.coder, brain)
        got = earn_setting_records(coder, Reader(brain, codecs), topics, f"train-{a.seed}")
        save_records(a.out, a.seed, a.coder, got)
        return
    if a.records is None:
        p.error("train needs --records")
    questions = with_setting_records(topics, load_records(a.records, a.seed)["records"])
    if any(differences(questions).values()):
        raise SystemExit("the settings differ in something they must not; nothing is trained")
    pools = SettingPools(questions)
    for name, arm in names.items():
        if a.only not in (None, name):
            continue
        gate, checked = train(brain, codecs, pools, a.seed, arm, a.steps)
        config = {
            "d_note": brain.d,
            "name": arm,
            "seed": a.seed,
            "steps": a.steps,
            "refusal follows": "the weakest pick",
            "training stream": checked["digest"],
        }
        save_weights(gate, a.out / gate_file(arm, a.seed), "transfer gate", config)
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
