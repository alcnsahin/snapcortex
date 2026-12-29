"""The ``snapcortex`` command.

snapcortex info PACK          what a pack contains
snapcortex demo               plug a pack in, ask it tasks, run the code
snapcortex verify             check weights and packs against their digests
snapcortex conclude STUDY     recompute a study's conclusions from the recorded answers
snapcortex exam STUDY         take an exam again and record new answers
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

STUDIES = ("III-C", "III-A-1.0", "III-A-1.1")
TRANSFER = "III-A-2-N"
"""Study with an exam program of its own, :mod:`snapcortex.studies.transfer_exam`."""
FACTORS = "III-A-3"
"""The same, :mod:`snapcortex.studies.factors_exam`. Its conclusions are about transitions."""
MANIFEST = "SHA256SUMS"


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point; returns the exit status."""
    parser = argparse.ArgumentParser(
        prog="snapcortex", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("info", help="what a pack contains")
    p.add_argument("pack", nargs="+", type=Path)
    p.set_defaults(run=info)

    p = commands.add_parser("demo", help="plug a pack in, ask it tasks, run the code")
    p.add_argument("--pack", type=Path, default=Path("packs/topic-35.scx"))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--tasks", type=int, default=5)
    p.add_argument("--steps", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(run=demo)

    p = commands.add_parser("verify", help="check weights and packs against their digests")
    p.add_argument("folder", nargs="*", type=Path, default=[Path("weights"), Path("packs")])
    p.set_defaults(run=verify)

    p = commands.add_parser("conclude", help="recompute conclusions from recorded answers")
    p.add_argument("study", choices=(*STUDIES, TRANSFER, FACTORS))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--seeds", nargs="+", type=int, help="default: the first group of the study")
    p.add_argument("--out", type=Path, help="write the conclusions (.json) and measures (.csv)")
    p.set_defaults(run=conclude)

    p = commands.add_parser("exam", help="take an exam again")
    p.add_argument("study", choices=("I-1.0", "II-1.0", *STUDIES))
    p.add_argument("--weights", type=Path, default=Path("weights"))
    p.add_argument("--packs", type=Path, default=Path("packs"))
    p.add_argument("--coder", type=Path, help="III-*: the coder to examine or to gate")
    p.add_argument("--gates", type=Path, help="III-A-*: folder with NAME_SEED.safetensors")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--old-threshold", type=float, help="III-A-1.1: threshold of E0")
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(run=exam)

    args = parser.parse_args(argv)
    run: Callable[[argparse.Namespace], int] = args.run
    try:
        return run(args)
    except ModuleNotFoundError as e:
        if e.name not in ("torch", "safetensors"):
            raise
        hint = "install the 'brain' extra, as the README shows"
        print(f"snapcortex: this command needs {e.name}; {hint}", file=sys.stderr)
        return 1
    except BrokenPipeError:  # the reader, for example ``head``, has seen enough
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 1
    except (FileNotFoundError, ValueError) as e:
        print(f"snapcortex: {e}", file=sys.stderr)
        return 1


def info(args: argparse.Namespace) -> int:
    """Print the header of each pack."""
    from .packs import read_header

    for path in args.pack:
        h, body = read_header(path)
        notes = ", ".join(f"{n} {k}" for k, n in h.counts.items())
        content = ", ".join(f"{k} {v}" for k, v in h.content.items())
        print(f"{h.name}  ({path.stat().st_size:,} bytes, {len(body):,} of them knowledge)")
        print(f"  notes      {h.notes}: {notes}")
        print(f"  links      {h.links}")
        print(f"  stored as  {content}; addresses {h.address}")
        print(f"  recall     {h.k} notes, {int(h.recall['hops'])} hops")
        if h.signs:
            print(f"  new signs  {h.signs['vectors']} meanings, {len(h.signs['outputs'])} spelling")
        print(f"  sha256     {h.sha256}")
    return 0


def _load_parts(weights: Path) -> tuple[Any, Any]:
    from .weights import load_brain, load_codecs

    codecs = load_codecs(weights / "codec-linear.safetensors", weights / "codec-short.safetensors")
    return load_brain(weights / "brain.safetensors"), codecs


def demo(args: argparse.Namespace) -> int:
    """Answer a few new tasks with nothing but the pack, and once more without it."""
    from .coder import recall_for_task
    from .library import execute
    from .packs import load_pack
    from .studies.natural import rebuild_world
    from .training.common import quiet_cpu
    from .weights import load_coder

    quiet_cpu()
    brain, codecs = _load_parts(args.weights)
    coder = load_coder(args.weights / "coder.safetensors", brain)
    pack = load_pack(args.pack, codecs)
    world = rebuild_world(brain, pack)  # only to invent the tasks and to run the code
    h = pack.header
    print(f"Plugged in {h.name}: {h.notes} notes and {h.links} links in ", end="")
    print(f"{args.pack.stat().st_size:,} bytes. The brain has never seen these libraries.\n")
    r = random.Random(args.seed)
    drawn = [world.draw_task(r, args.steps) for _ in range(args.tasks)]
    found = [
        recall_for_task(pack.network, world.address, project, task.text, h.k)
        for project, _, task in drawn
    ]
    tasks = [t for *_, t in drawn]
    codes = coder.solve([pack.memory(x) for x in found], tasks)
    blank = coder.solve([None] * len(tasks), tasks)
    passed = [0, 0]
    for (project, li, task), code, without in zip(drawn, codes, blank, strict=True):
        library = world.libraries[li]
        result, control = execute(library, task, code), execute(library, task, without)
        passed = [passed[0] + result.passed, passed[1] + control.passed]
        print(f"project {project}: {task.text}")
        print(f"  with the pack     {code}")
        print(
            f"                    {result.outcome}{': ' + result.message if result.message else ''}"
        )
        print(f"  without the pack  {without}  ({control.outcome})\n")
    print(f"Correct with the pack: {passed[0]} of {len(tasks)}. Without it: {passed[1]}.")
    return 0


def verify(args: argparse.Namespace) -> int:
    """Compare every file listed in ``SHA256SUMS`` with its digest."""
    bad = 0
    for folder in args.folder:
        for line in (folder / MANIFEST).read_text(encoding="utf-8").splitlines():
            digest, name = line.split(maxsplit=1)
            file = folder / name
            if not file.exists():
                state = "missing"
            elif hashlib.sha256(file.read_bytes()).hexdigest() != digest:
                state = "CHANGED"
            else:
                state = "ok"
            bad += state != "ok"
            print(f"{state:8} {file}")
    return int(bad > 0)


def conclusions(study: str, results: Path, seeds: Sequence[int]) -> dict[str, Any]:
    """Run the decision program of ``study`` on the recorded answers. Needs NumPy only."""
    from .studies import (
        conflict_decide,
        factors_decide,
        gate_decide,
        sources_decide,
        transfer_decide,
    )

    programs = {
        "III-C": conflict_decide.decide,
        "III-A-1.0": gate_decide.decide,
        "III-A-1.1": sources_decide.decide,
        TRANSFER: transfer_decide.decide,
        FACTORS: factors_decide.decide,
    }
    return programs[study](results / study / "answers", seeds)


def write_conclusions(result: dict[str, Any], out: Path) -> None:
    """Conclusions as JSON; the measures of every condition beside them as CSV."""
    out.parent.mkdir(parents=True, exist_ok=True)
    kept = {k: v for k, v in result.items() if k != "measures"}
    out.write_text(json.dumps(kept, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    rows = result["measures"]
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def conclude(args: argparse.Namespace) -> int:
    """Print every claim with its conclusion and the value of every seed."""
    transitions = args.study == FACTORS
    seeds = args.seeds or ([20, 21, 22, 23] if transitions else [0, 1, 2, 3])
    result = conclusions(args.study, args.results, seeds)
    print(f"{result['protocol']}, seeds {seeds}", end="")
    if transitions:  # it stops by itself if the exam is not the locked one
        print()
        for name, c in result["transitions"].items():
            print(f"\n{name}  {c['conclusion'].upper()}")
            for what in ("justified refusal", "needless refusal", "correct choice"):
                _print_value(what, c[what], 1)
        print()
        for name, text in result["conclusions"].items():
            print(f"{name}: {text}")
        if args.out:
            write_conclusions(result, args.out)
        return 0
    print(", exam valid" if result["validity"]["exam valid"] else ", EXAM NOT VALID")
    for name, c in result["conclusions"].items():
        print(f"\n{name}  {c['conclusion'].upper()}  {c['claim']}")
        for what, value in c.items():
            if what not in ("claim", "conclusion"):
                _print_value(what, value, 1)
    if args.out:
        write_conclusions(result, args.out)
    return 0


def _print_value(name: str, value: Any, depth: int) -> None:
    indent = "    " * depth
    if isinstance(value, dict) and "seeds" in value:
        low, high = value["95%"]
        seeds = ", ".join(f"{s:g}" for s in value["seeds"])
        print(f"{indent}{name}: {value['mean']:g} [{low:g}; {high:g}]  seeds {seeds}")
    elif isinstance(value, dict):
        print(f"{indent}{name}")
        for k, v in value.items():
            _print_value(k, v, depth + 1)
    elif isinstance(value, list) and value and all(isinstance(v, int | float) for v in value):
        print(f"{indent}{name}: {' / '.join(f'{v:g}' for v in value)}")
    elif value:
        print(f"{indent}{name}: {', '.join(value) if isinstance(value, list) else f'{value:g}'}")


def exam(args: argparse.Namespace) -> int:
    """Take one exam again and write the answers."""
    from .training.common import quiet_cpu

    quiet_cpu()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    brain, codecs = _load_parts(args.weights)
    if args.study in ("I-1.0", "II-1.0"):
        result = _pack_studies(args, brain, codecs)
        args.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=1))
        return 0
    from .weights import load_abstaining, load_gate

    if args.coder is None:
        raise ValueError(f"{args.study} needs --coder")
    coder = load_abstaining(args.coder, brain)
    if args.study == "III-C":
        from .studies import conflict_exam

        items = conflict_exam.build_exam(brain, codecs, args.packs)
        conflict_exam.take_exam(coder, items, args.coder.stem).save(args.out)
        return 0
    if args.gates is None:
        raise ValueError(f"{args.study} needs --gates")

    def gate(name: str) -> Any:
        file = "record+links" if name == "E0" else name.replace("/", "_")
        return load_gate(args.gates / f"{file}_{args.seed}.safetensors")

    from .studies import gate_exam, sources_exam

    if args.study == "III-A-1.0":
        parts, reader = gate_exam.prepare(brain, codecs, coder, args.seed, args.packs)
        gate_exam.take_exam({"C1": coder}, parts, reader, gate, args.seed).save(args.out)
        return 0
    if args.old_threshold is None:
        raise ValueError("III-A-1.1 needs --old-threshold, the threshold of E0 in III-A-1.0")
    parts, reader = gate_exam.prepare(
        brain,
        codecs,
        coder,
        args.seed,
        args.packs,
        "III-A-1.1",
        sources_exam.TOPICS,
        sources_exam.CALIBRATION,
        blanks=False,
    )
    table = sources_exam.take_exam(coder, parts, reader, gate, args.seed, args.old_threshold)
    table.save(args.out)
    return 0


def _pack_studies(args: argparse.Namespace, brain: Any, codecs: Any) -> dict[str, Any]:
    from .studies import pack_exam, signs_exam
    from .weights import load_coder

    coder = load_coder(args.weights / "coder.safetensors", brain)
    if args.study == "I-1.0":
        solver = pack_exam.symbolic(coder)
        got = pack_exam.take_exam(brain, codecs, args.packs, args.seed, solver)
        return {c: {str(n): v for n, v in rows.items()} for c, rows in got.items()}
    return {
        family: signs_exam.take_exam(brain, codecs, coder, args.packs, family, args.seed)
        for family in ("pipe", "combo")
    }


if __name__ == "__main__":
    raise SystemExit(main())
