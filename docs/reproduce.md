# Reproducing the studies

```bash
pip install -e ".[brain,dev]"
```

Everything runs on a CPU. The studies ran with one thread per process and denormal numbers set to
zero, and the exam commands do the same. The versions used were Python 3.13, PyTorch 2.16 and NumPy
2.5 on x86-64. Other processors and versions may round differently and change a few answers.

## 1. Check the conclusions (seconds, NumPy only)

```bash
snapcortex conclude III-C
snapcortex conclude III-A-1.0 --seeds 4 5 6 7
snapcortex conclude III-A-1.1 --out my-conclusions.json
python scripts/tables.py --check
```

`results/STUDY/answers/*.npz` holds the outcome of every single exam question: one table for each of
the 33 coders in III-C, one table per seed in the gate studies. The decision programs read nothing
else. The `.csv` files next to the conclusions list all measures for every condition.

For Studies I and II, `results/I-1.0` and `results/II-1.0` hold the recorded scores per pack and per
seed.

## 2. Take an exam again

| Command | Time on one core |
| --- | --- |
| `snapcortex exam I-1.0 --seed 0 --out i.json` | 2 minutes |
| `snapcortex exam II-1.0 --seed 0 --out ii.json` | 1 minute |
| `snapcortex exam III-C --coder weights/conflict/c1_0.safetensors --out c1_0.npz` | 4 minutes |
| `snapcortex exam III-A-1.1 --coder weights/conflict/c1_0.safetensors --gates weights/gates --seed 0 --old-threshold 0.3206 --out seed_0.npz` | 20 minutes |

`0.3206` is the refusal threshold that E0 got in III-A-1.0; it is stored in the head of the recorded
table. `AnswerTable.load(...)` in `snapcortex.studies.answers` opens the tables for comparison.

## 3. Train

```bash
# III-C: one arm, one seed (about 25 minutes)
python -m snapcortex.training.conflict C1 1 out/c1_1.safetensors

# III-A: one gate on top of the C1 coder of the same seed
python -m snapcortex.training.gate record+links 1 out/record+links_1.safetensors \
    --coder out/c1_1.safetensors
python -m snapcortex.training.gate E3 1 out/E3_1.safetensors --coder out/c1_1.safetensors
```

The brain, the alphabets and the coder can be trained with `snapcortex.training.brain`, `.codec` and
`.coder`. The published brain and alphabets went through several rounds of training while the project
was still exploring, so these commands produce models of the same kind, not the same numbers.
Training the brain from scratch takes hours on a CPU.

## What was compared with the original code

This repository is a rewrite of the code that made the results. Before publication, old and new code
were run side by side:

- 1,500 random libraries, tasks, notes and outcomes; worlds; pack contents; programs; the
  compression search; signs; the conflict generator and solver; gate questions, sources and
  decisions: identical.
- The first 12 training steps of a conflict coder and of two gates: identical weights.
- All conclusions of Study III, both groups of seeds: identical.
- Exams taken again with the new code, every column of every recorded answer: III-C for the starting
  coder and for C1 seed 0 (14,230 questions each), and III-A-1.0 (without the two arms of the
  control brain that sees the tag) and III-A-1.1 for seed 0: no difference. One refusal threshold
  differed in the fourth decimal. Study I seed 0 and Study II seeds 0 and 3: equal scores.

The random strings that seed the studies are partly Turkish, the working language of the project.
They are kept in `_seeds.py`, because translating them would change every exam.

## What this release does not contain

- **Weights of the other seeds.** Of the 32 conflict coders and 112 gates only those needed to take
  III-A-1.1 again for seed 0 are included, to keep the repository small. The answers of all of them
  are in `results/`.
- **Scripts of some side analyses** of Study I: ablation, transfer between topics, damage to packs,
  reading the alphabet, growing libraries. Their recorded results are included.
- **Two controls**: compression in which the brain was trained along, and a brain that sees the tag
  itself. Their results are in the recorded files (`brain trained too`, `C1-tag`).
