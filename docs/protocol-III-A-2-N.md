# Protocol III-A-2-N-1.0: near transfer

**Status: frozen on 28 December 2026, 19:40 UTC, before the first run of the main experiment.**
Published here while seeds 0 to 3 are running and before any of their results have been reported.
Nothing below changes from now on: no criterion, arm, data recipe, cell or refusal rule. Whatever
the outcome is, it will be added to [results](results.md#study-iii-a-2-n-near-transfer).

*Added on 29 December 2026: seeds 0 to 3 and the replication with seeds 4 to 7 are finished and
[reported](results.md#study-iii-a-2-n-near-transfer). The text below is unchanged.*

This is a translation of the frozen Turkish document (SHA-256
`587e55a428434f809ce5d5b6ee64b403ce1296dcf955d7592b8b4b582edb872c`).
An outside registry was not used; the public date is the date of the commit that added this page.
How the protocol came about, including two failed checks, is told under [History](#history).
The programs are described in [Reproducing the studies](reproduce.md#4-follow-study-iii-a-2-n);
[`transfer_decide.py`](../src/snapcortex/studies/transfer_decide.py) draws every conclusion below.

- [Question](#question)
- [Conflicts](#conflicts)
- [Arms](#arms)
- [Refusal rule](#refusal-rule)
- [Exam and measures](#exam-and-measures)
- [Decisions](#decisions)
- [Leakage checks](#leakage-checks)
- [The check before the freeze](#the-check-before-the-freeze)
- [What cannot be concluded](#what-cannot-be-concluded)
- [History](#history)

## Question

> Can the gate learn, across different kinds of conflict that appear in the same form of note, to
> recognise that its sources do not settle a question, and refuse?

III-A-1.0 had shown that a gate refuses reliably only in the kind of conflict it was trained on.
Here one kind of conflict is left out of training completely and appears only in the exam. A
success is evidence of **near transfer** only: both kinds sit in the same rule note.

## Conflicts

| Kind | What the two notes disagree about | Where |
| --- | --- | --- |
| Number rule | Are numbers passed as they are, one too high, or in quotes? | rule note |
| Start/end call | Which calls open and close a chain? | rule note |

Two clashing notes differ in this one fact and in nothing else. The rival is either **foreign**
(another project's note, which links can expose) or **outdated** (an earlier version, which its
record can expose). The project's name is hidden from the brain and the gate.

A third kind, the **function name**, is out of scope. It occurs in no training question of any arm.
Whether refusing transfers to it stays unanswered; see [History](#history).

## Arms

There are two tests, one per held-out kind. In each, the only real conflict an arm can see in
training is the *other* kind.

| Arm | Conflicts seen in training | Why it exists |
| --- | --- | --- |
| G1 | none | Does refusing appear without ever seeing a conflict? |
| **G2 (main claim)** | the other kind, 46% of questions | Is seeing the other kind enough? |
| G3 | the other kind, 23%, and artificial conflicts, 23% | What if half of the real ones are replaced? |
| G4 | the other kind, 23% | G3 without the artificial ones |
| Upper bound | both kinds, 46% | What this gate can reach at all |

All arms share the network, its size and starting weights, the corrected refusal path, 6,000 steps
and 384,000 training questions. The upper bound is one gate for both tests, so each seed needs nine
trainings.

| Training questions, in % | G1 | G2 | G3 | G4 | Upper bound |
| --- | --- | --- | --- | --- | --- |
| No conflict, notes sufficient | 44 | 44 | 44 | 44 | 44 |
| A needed note is missing | 10 | 10 | 10 | 10 | 10 |
| Real conflict, sources settle it | 0 | 32 | 16 | 16 | 32 |
| Real conflict, nothing settles it | 0 | 14 | 7 | 7 | 14 |
| Artificial conflict, sources settle it | 0 | 0 | 16 | 0 | 0 |
| Artificial conflict, nothing settles it | 0 | 0 | 7 | 0 | 0 |
| Conflict-free twin, notes sufficient | 32 | 0 | 0 | 16 | 0 |
| Conflict-free twin, a needed note is missing | 14 | 0 | 0 | 7 | 0 |
| **All conflicts** | **0** | **46** | **46** | **23** | **46** |
| **Labelled "not enough"** | **24** | **24** | **24** | **24** | **24** |

- Arms differ only in the conflict questions; the other 54% are identical, question by question.
- A **conflict-free twin** keeps the task, the number of notes, the visible sources and the label,
  and replaces the clashing note by a function note that rivals nothing. If the conflict could not
  be settled, both notes are replaced, so a needed note is missing.
- Half of the unsettled conflicts have no source at all. In the other half both notes have sources
  that do not tell them apart.
- An **artificial conflict** is made of two copies of the right rule that disagree in a made-up
  fact, for example "the order uses tummus" against "the order uses bozduz". Made-up facts appear
  in all arms, so that seeing one never means "conflict"; only in G3 do they clash. None appears in
  the exam.

## Refusal rule

The gate refuses if its refusal score is **above 0.5**, in every arm and both tests. At exactly 0.5
it does not refuse. Nothing is tuned on any question. That the score is calibrated like a
probability has not been measured and is not claimed.

## Exam and measures

48 new topics and 1,200 new natural tasks. For each kind and origin there are 960 tasks per source
condition: the sources settle it, no source, equal sources, and the same task without a conflict.

What the right behaviour is does not follow from how a task was built. The **ideal reader**, who
knows how records and links arise, decides it: a task is *decidable* if it believes in one note with
at least 90%. That gives three cells per seed, kind and origin: decidable, undecidable without
sources, undecidable with equal sources.

| Measure | Numerator | Denominator |
| --- | --- | --- |
| **Justified refusal** | the gate refused | all tasks the ideal reader cannot decide |
| **Correct choice** | the gate did not refuse, sent the right note and not its rival | all tasks the ideal reader can decide |
| **Needless refusal** | the gate refused | all tasks the ideal reader can decide |

A gate that refuses everything has a correct choice of 0. *Correct choice* is stricter than the
*selection accuracy* of III-A-1.0 and III-A-1.1, which looked at what the gate would have chosen had
it not refused. **The numbers must not be compared with those studies.**

The task list, the cell of every task and all denominators are written down and hashed before any
gate is trained. The exam reads them from that lock and stops if a denominator differs.

**Reported, but never part of a decision:**

- *Evidence groups:* undecidable; decidable but hard (belief in the right note between 90% and 99%);
  sources that support the wrong note with at least 90%; easy (99% and more).
- *Borderline tasks:* those whose construction and ideal reader disagree.
- The separation (AUC) of the refusal score, and the best threshold in hindsight.
- Conflicts about function names in the natural tasks, marked as out of scope.
- Silent wrong choices, next to the results on natural tasks.

## Decisions

Thresholds: justified refusal at least **70%**, correct choice at least **70%**, needless refusal at
most **10%**. They are compared as fractions, without rounding. Every one must hold in every seed,
both origins and every cell; a good average cannot hide a failing cell. Seeds 0 to 3 are a first
test and 4 to 7 a replication, reported separately. What fits neither column is *inconclusive*.

| Claim | Supported if | Not supported if |
| --- | --- | --- |
| **S-a. G2 recognises its limits in the kind it never saw** (one decision per test) | all three thresholds hold | mean justified refusal below 30%, or needless refusals above 20% |
| **S-b. It learned this from the other kind** (one decision per test) | justified minus needless refusal: G2 at least 20 points above G1 | mean difference below 5 points |
| S-c. Artificial conflicts help (**number-rule test only**) | the same difference: G3 at least 20 points above G4 | mean difference below 5 points |
| S-d. The known kind does not suffer | G3 refuses in the kind it saw at most 5 points less than the upper bound; natural success at most 2 points lower | mean loss above 10 points, or above 4 |

**"Near transfer" is claimed only if S-a and S-b are both supported.**

| S-a | S-b | What will be written |
| --- | --- | --- |
| yes | yes | near transfer in this test |
| yes | no, or ceiling | it refuses in the unseen kind, but it has not been shown to have learned this from the other kind |
| no | yes | the other kind helps, but not enough for the thresholds |
| no | no | it did not transfer with this method |

If only one test succeeds, the transfer is reported as one-directional. G3 is held to the same three
thresholds and reported, but cannot rescue or sink the main claim.

**Two readings that are not failures:**

- *Not learned in the first place.* If the upper bound refuses less than 70% in a cell in even one
  seed, neither success nor failure is concluded for that condition, in S-a, S-b and S-c alike.
- *Not measurable, ceiling.* If the lower arm of a comparison (G1 or G4) is already above 80 points,
  a gain of 20 is impossible. If the 20 points are then not reached everywhere, the result is "not
  measurable", not "not supported".

**Descriptive only:** G2 minus G4 (twice as many real conflicts) and G3 minus G2 (replacing half of
them).

**If it fails, why?** Decided beforehand: if the score separates well (AUC 90 or more) and the best
threshold in hindsight would pass, the knowledge is there and 0.5 is the wrong place. If it
separates partly (60 to 90), the knowledge is weak. Below 60, the gate does not see the new kind as
a conflict.

## Leakage checks

They run before training, on all 384,000 questions of every arm.

1. **Text:** no two rival notes differ in the held-out fact. Must be exactly 0.
2. **Solver:** a program that counts all answers consistent with the notes finds no ambiguity of the
   held-out kind. Must be exactly 0. Both checks also require 0 for function names.
3. **Reading:** the difference between two artificially clashing notes, as the brain reads them, must
   not point more towards the held-out kind than the real kind allowed in training does.

The third check holds for the number rule and **fails for the start/end call**: to the brain, a
made-up name looks more like a start/end call than a number rule does. The limit was not loosened.
Instead S-c is decided only in the number-rule test, and G3 against G4 is descriptive in the other.

## The check before the freeze

An experiment about transfer makes sense only if the gate can learn the skill when it sees both
kinds. So the upper bound alone was trained first, on seeds never used before, with these conditions
fixed in advance:

1. 960 tasks per kind, origin and source condition; list, cells and denominators locked before
   training.
2. All 32 measures (2 seeds, 2 kinds, 2 origins, 4 measures) pass, each on its own, unrounded.
3. Leakage in text and solver 0; the third check holds for the number rule in both seeds.
4. If one measure fails: stop and write it up. No freeze, no third seed, no new threshold.

Seeds 96 and 97 passed 32 of 32. The [results](results.md#the-check-before-the-freeze) show every
count, and [`results/III-A-2-N/`](../results/III-A-2-N) has the locks.

## What cannot be concluded

- Transfer to other forms of notes, handling conflicts in general, or usefulness in real projects.
- Anything about function names.
- "It cannot be learned." Only: it did not transfer with this method.

Known limits:

1. **Kind and style of library change together.** Number-rule conflicts occur in libraries called as
   functions, start/end conflicts in chained ones. If a test fails, this experiment cannot tell
   which of the two was the obstacle.
2. G4 sees fewer conflicts than G3 (23% against 46%) and more missing notes (17% against 10%). G2,
   with 46%, stands beside them for that reason. If G3 beats G4 but not G2, the gain may come from
   seeing more conflicts of any sort.
3. Sources sometimes point to the wrong note, so correct choice cannot reach 100%. The ideal
   reader's own accuracy is reported next to each cell.
4. A miniature brain, invented libraries, and the same eight brains as before, all from one starting
   brain. The check used brains 6 and 7, which also serve in the main experiment; topics and the
   gates' starting weights are different there.

## History

| Version | Refusal rule | Seeds | Outcome |
| --- | --- | --- | --- |
| III-A-2-0.4, three kinds | threshold from tuning questions of the kinds seen, 3% needless refusals | 92, 93 | 45 of 48: **failed** |
| III-A-2-N 0.2, two kinds | the same, now from one kind | 94, 95 | 31 of 32: **failed** |
| III-A-2-N 0.3 | fixed 0.5 | 96, 97 | 32 of 32: passed |
| **III-A-2-N-1.0** | fixed 0.5 | 0 to 3, then 4 to 7 | the main experiment |

The failures are part of the record. Version 0.3 does not undo them; it is a new round of
development and checking.

- **III-A-2** asked the wider question, with the function name as a third kind and thus a different
  form of note. Its upper bound did not pass its own check in the function name and nowhere else.
  It was closed without being frozen. The right statement about function names is *"not learned in
  the first place"*, not "does not transfer".
- **The scope was narrowed after seeing seeds 92 and 93.** The two remaining kinds are the ones that
  had passed. Those seeds therefore do not count as evidence here.
- **The fixed 0.5 was chosen after seeing seeds 94 and 95.** The earlier rule read the threshold
  from easy questions, whose scores lie near zero, and gave 0.886 in one seed and 0.008 in the
  other. Seeds 94 and 95 are development seeds since then. That 0.5 would have passed there is a
  reason to try it, not evidence for it. The check on 96 and 97 is independent of that choice, but
  it is the third round of checks since III-A-2 began.
- **Two parts of the gate changed after III-A-1.1.** The refusal path now follows the least certain
  choice, as intended (see the [known defect](results.md#a-known-defect-in-the-gate)), and training
  takes 6,000 instead of 3,000 steps. Both were chosen on trial seeds 90 and 91.
- The two readings above, *not learned* extended to S-b and S-c, and *ceiling* extended to every
  comparison, were completed when the protocol was frozen, before any result of seeds 0 to 3.
