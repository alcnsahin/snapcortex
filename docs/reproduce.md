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
snapcortex conclude III-A-2-N
snapcortex conclude III-A-2-N --seeds 4 5 6 7
snapcortex conclude III-A-3
snapcortex conclude III-A-3 --seeds 24 25 26 27
python scripts/tables.py --check
```

`results/STUDY/answers/*.npz` holds the outcome of every single exam question: one table for each of
the 33 coders in III-C, one table per seed in the gate studies. The decision programs read nothing
else. The `.csv` files next to the conclusions list all measures for every condition.
[`results/README.md`](../results/README.md) explains the columns.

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

## 4. Follow Study III-A-2-N

Every program of the study is here. Seed 96 repeats the check that came before the freeze; its
published lock, leakage counts and 16 measures are in `results/III-A-2-N/`. It uses the C1 coder of
seed 6, which has to be trained first, as shown above.

```bash
train="python -m snapcortex.training.transfer"
exam="python -m snapcortex.studies.transfer_exam"

# Training questions: let the coder earn the records, then look for leakage
$train records 96 train-96.json   --coder out/c1_6.safetensors
$train check   96 leakage-96.json --records train-96.json

# Exam: records, then the lock. Compare it with the published one before training anything
$exam records 96 exam-96.json --exam 0.3 --coder out/c1_6.safetensors
$exam lock    96 lock-96.json --exam 0.3 --records exam-96.json

# The upper bound, and the check
$train train 96 gates --records train-96.json --only upper-bound
$exam  check 96 check-96.json --exam 0.3 --records exam-96.json --gates gates \
    --lock results/III-A-2-N/lock-96.json.gz
```

On one core, earning the records takes about 20 minutes for the training questions and 10 for the
exam, and training one gate about 20 minutes.

For the main experiment, use seeds 0 to 7 with the C1 coder of the same seed, leave out
`--exam 0.3` and `--only`, and finish with `$exam take SEED answers/seed_SEED.npz ...` and
`python -m snapcortex.studies.transfer_decide answers conclusions.json`.

Only records are stored between the steps. Questions follow from the seed, so they are built again
each time, and the programs stop if stored records do not fit them. The exam is compared with its
lock task by task.

## 5. Follow Study III-A-3

The same steps, with one difference: every question is written in five settings that share their
tasks, records and links. Seed 98 repeats the check before the freeze. It uses the C1 coder with the
number *seed modulo 8*, here 2.

```bash
train="python -m snapcortex.training.factors"
exam="python -m snapcortex.studies.factors_exam"

# Training questions: records, then the equality of the settings and the leakage of all seven arms
$train records 98 train-98.json   --coder out/c1_2.safetensors
$train check   98 leakage-98.json --records train-98.json

# Exam: records, then the lock. Compare its rows with the published ones
$exam records 98 exam-98.json --exam 0.2 --coder out/c1_2.safetensors
$exam lock    98 lock-98.json --exam 0.2 --records exam-98.json

# The upper bound, its answers, and the 40 measures of this seed
$train train 98 gates --records train-98.json --only upper-bound
$exam  take  98 seed_98.npz --exam 0.2 --records exam-98.json --gates gates --only upper-bound \
    --lock results/III-A-3/lock-98.json.gz
$exam  check 98 check-98.json --answers seed_98.npz
```

`$exam check 98 check-98.json --answers results/III-A-3/answers/seed_98.npz` counts the published
measures again and needs no training.

For the main experiment, use seeds 20 to 23, leave out `--exam 0.2` and `--only`, and finish with
`python -m snapcortex.studies.factors_decide answers conclusions.json`. The replication has exam
questions of its own: seeds 24 to 27 with `--exam 1.0-replication`, and `--seeds 24 25 26 27` at the end.

## 6. Follow the check of Study III-B

A hint is learned with a frozen gate, so the gate comes first: the one of III-A-3 that sees conflicts
in N-old only. Seed 101 is the one that failed; its coder is number 5.

```bash
gate="python -m snapcortex.training.factors"
hint="python -m snapcortex.training.hints"
exam="python -m snapcortex.studies.factors_exam"

# The gate
$gate records 101 train-101.json --coder out/c1_5.safetensors
$gate train   101 gates --records train-101.json --only N-old

# Exam: records, then the lock. Compare its rows with the published ones
$exam records 101 exam-101.json --exam III-B-0.2 --coder out/c1_5.safetensors
$exam lock    101 lock-101.json --exam III-B-0.2 --records exam-101.json

# New topics, the notebooks with the gate's mistakes, and two writings of four hints
$hint records  101 book-101.json --coder out/c1_5.safetensors
$hint notebook 101 books --records book-101.json --gates gates
$hint learn    101 hints --records book-101.json --gates gates --notebooks books

# The exam and the 72 measures of this seed
python -m snapcortex.studies.hints_exam 101 answers/seed_101.npz --records exam-101.json \
    --lock results/III-B/lock-101.json.gz --gates gates --hints hints
python -m snapcortex.studies.hints_check answers check.json --seeds 101
```

`python -m snapcortex.studies.hints_check results/III-B/answers check.json` counts all 144 published
measures again; it needs NumPy only.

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

The programs of III-A-2-N were compared in the same way:

- All tasks of the main exam, 13,440 controlled and 1,200 natural: identical.
- The whole check on seeds 96 and 97, repeated from the start with the new code: the same records,
  all 11,520 rows of each published lock, the leakage counts and digests of all nine training
  streams and, after training the upper bound again, all 32 measures with every count and interval.
- The first 12 training steps of G1, G3 and the upper bound: identical weights. G1 to G4 were not
  trained to the end again.
- The decision program on random decisions in which claims succeed, fail, hit the ceiling or were
  not learned in the first place: the same conclusions and numbers.
- Both groups of seeds, from the 161,040 recorded answers of each seed: all 16 conclusions, every
  other number in the recorded files and the counts of all 616 cells per group are identical. The
  exam tasks are the 11,520 locked ones in every seed.

The programs of III-A-3:

- All tasks of both exams, 63,360 questions, and 5,292 training questions: identical notes, links,
  sources and order.
- The exam of the check before the freeze, seeds 98 and 99, repeated with the new code: the same
  records and all 5,760 rows of each published lock.
- The published answers of that check give the same 80 measures, with every count and interval.
- The first 12 training steps of all seven arms, and the audits of their questions: identical
  weights, counts and digests. No gate of this study was trained to the end again.
- The decision program on eight kinds of random decisions: the same conclusions, sentences and
  numbers.
- Both groups of seeds, from the 221,760 recorded decisions of each seed: all 16 transitions, every sentence,
  every other number in the recorded files and the counts of all 924 cells per group are
  identical. The tasks are
  the 5,760 locked ones in every seed.

The programs of the check of III-B:

- The exam of seeds 100 and 101, repeated with the new code: all 5,760 rows of each published lock and
  all denominators.
- 10,584 questions for notebooks, the notebooks drawn from them, and the first 60 training steps of
  both writings of all four hints, with one and the same gate: identical questions, pages and numbers. With
  those hints the gate chose the same notes; its refusal scores agree to nine decimals.
- From the 51,840 recorded decisions of each seed: all 144 measures with every count and interval.
  No gate or hint of this study was trained to the end again.

The random strings that seed the studies are partly Turkish, the working language of the project.
They are kept in `_seeds.py`, because translating them would change every exam.

## What this release does not contain

- **Weights of the other seeds.** Of the 32 conflict coders and 112 gates only those needed to take
  III-A-1.1 again for seed 0 are included, to keep the repository small. The answers of all of them
  are in `results/`.
- **The program of III-A-2** with three kinds of conflict. Its check failed and the study never
  started; the counts of the check are in `results/III-A-2`. III-A-2-N uses the same construction
  for the two kinds that remain.
- **Scripts of some side analyses** of Study I: ablation, transfer between topics, damage to packs,
  reading the alphabet, growing libraries. Their recorded results are included.
- **The measurements made before III-A-3**: how well the brain reads fourteen wordings of the new
  function form, and how similar the settings look to it. The numbers are in
  `results/III-A-3/before-training.json`. The equality of the settings can be checked with
  `training.factors check`.
- **The later stages of III-B**: random hints, practice without right answers and the decision program for the 12
  transitions. They were written but never run, because the check failed.
- **Two controls**: compression in which the brain was trained along, and a brain that sees the tag
  itself. Their results are in the recorded files (`brain trained too`, `C1-tag`).
