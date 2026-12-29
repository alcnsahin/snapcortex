# Protocol III-A-3-1.0: why did near transfer fail?

**Status: frozen on 29 December 2026, 08:29 UTC.** Published here while the main experiment is running
and before any of its results have been reported. The decision rules, and every sentence that may follow
from them, were written before any gate that sees only one setting was trained. Before that, the
programs had only been tried out to see whether they run (seed 90, at most 8 topics, 40 training
steps); nothing was decided from it.

Nothing below changes from now on. If a problem turns up, it is recorded as a result of this
protocol; a new rule would mean a new experiment. Results will be added to
[results](results.md#study-iii-a-3-kind-or-form), whatever they are. *(Both groups of seeds are there
since 29 December 2026.)*

This is a translation of the frozen Turkish document (SHA-256
`10f96edca47717af025a65105c78c4872c90c56053d2ba21a075bddd36e61e01`), with the notes on its approval
left out. An outside registry was not used; the public date is the date of the commit that added
this page.

## Question

In [III-A-2-N](protocol-III-A-2-N.md) the gate did not refuse in a kind of conflict it had never
seen. But when the kind changed, the form of the library changed with it. Which of them breaks the
transfer: **the kind of conflict, the form of the library, or both?**

The experiment does not try to improve the gate and looks for no new threshold. It cannot show that
transfer is impossible or that something cannot be learned.

## Five settings

| Setting | What clashes | Form | The two clashing rule notes (example) |
| --- | --- | --- | --- |
| **N-func** | number rule | function (new) | `end with lundir(x) start with kaprup(x). numbers are passed` **`as they are`** / **`one larger than meant`** |
| **N-chain** | number rule | chain | `start with kaprup(x) end with .lundir(). numbers are passed` **`as they are`** / **`one larger than meant`** |
| **E-func** | calls at both ends | function (new) | `end with` **`lundir`**`(x) start with` **`kaprup`**`(x)` / `end with` **`voksan`**`(x) start with` **`galroz`**`(x)` |
| **E-chain** | calls at both ends | chain | `start with` **`kaprup`**`(x) end with .`**`lundir`**`()` / `start with` **`galroz`**`(x) end with .`**`voksan`**`()` |
| **N-old** (bridge) | number rule | old function, as in III-A-2-N | `call functions on x x n. numbers are passed` **`as they are`** / **`one larger than meant`** |

- The first four are a full **2x2**: two kinds, two forms. In both forms the rule note states **both**
  facts, and only one of them clashes.
- The form also changes the function notes: `miprer(x, n)` or `.miprer(n)`.
- **E-chain and N-old are the two conflicts of III-A-2-N.** Of these five settings, that study had
  tested only the way between N-old and E-chain.
- In the old function form only the number rule can clash, because it has no calls at the ends. So
  the bridge is not part of the 2x2 and is read separately.

**How the wording of the new form was chosen.** Fourteen wordings were tried. In most of them the
brain reads the note badly: with the first idea, the number rule was read in 50% of cases (chance is
33% with three options). In such a setting a gate would fail to refuse because it cannot read, not
because nothing transfers. The rule: the number rule is read in at least 97%, the average of the
start and end call is at most 5 points below the chain form, and among those the wording farthest
from the chain form wins. The rule was written after the first wordings had been tried. No gate saw
any of them.

## How everything else is kept equal

Every topic has eight projects. Each has a sibling that differs only in the number rule and one that
differs only in the calls at the ends. A task is built once and then written in all five settings.

| What is the same | Measured before training: 3 coders, 12 topics, 7,200 questions with a conflict each |
| --- | --- |
| text and operations of the task | 0 differences |
| number, operation and order of the notes | 0 differences |
| records and links | 0 differences |
| beliefs and decision of the ideal reader | 0 differences |
| number of programs that fit the notes | 0 differences |
| only the named fact clashes | 0 exceptions |

So **the denominators are identical in all five settings**. If a gate refuses in one setting and not
in another on the same question, the sources cannot be the reason. If one of the rows is not 0 for
any seed, training does not start.

**Where records come from:** 12 tasks that the coder really wrote and ran, in the chain form. The
record of an outdated note is the real history of a note whose number rule changed in half of the
tasks and whose calls changed in the other half; a coin decides, and all five settings get the same
record. The success rates of the two sources are close (largest gap 7 points).

**What could not be made equal:**

| | N-func | N-chain | E-func | E-chain | N-old |
| --- | --- | --- | --- | --- | --- |
| the clashing fact is read, % | 99.8 | 100 | 87 and 96 | 97 and 84 | 100 |
| median distance of the two clashing notes | 41 | 46 | 94 | 94 | 49 |

Between the forms, reading and distance are close. Between the kinds the distance doubles, because
two names change at once in a start/end conflict. That belongs to the kind; removing it would change
the kind. Therefore every comparison of kinds is made in both directions, and a setting must first
have been learned on its own.

## Why a bridge?

The new function form does not stand in for the old one. How much of the difference between two
clashing notes, as the brain writes them, lies along the directions of another setting?

| Difference in | along the directions of N-chain | along those of E-chain |
| --- | --- | --- |
| **N-chain** itself | 92% | 70% |
| **N-func**, new function form | 91% | 72% |
| **N-old**, old function form | **74%** | 69% |

In the new form a number conflict looks much like one in the chain form. In the old form it looks
about as foreign as a start/end conflict does. So neither change in III-A-2-N was a small one. This
is a hint, not a result, and no pattern is predicted here.

## Limit on what can be said about form

This was fixed together with the decisions and binds them:

> Before training, the new function form was found to resemble the chain form by 91% along the
> directions of N-chain. For the old function form it was 74%.
>
> If the change of form turns out not to break transfer, that holds only for the new function form
> tested here and for the similarity that was measured. It cannot be generalised to other function
> forms, or to forms further from the chain form.
>
> This experiment does not show that form does not break transfer in general; it only assesses the
> effect of the change of form that was tested.

The decision program adds this limit to every sentence that clears the form, and a test checks it for
every possible pattern. In the tables below such sentences are marked **(L)**. **(L-old)** is the
same limit for the old function form and its 74%.

## Arms

Seven gates are trained per seed. All see the same tasks in the same order; only the **setting in
which a conflict is written** differs.

| Arm | Conflicts seen in training |
| --- | --- |
| N-func, N-chain, E-func, E-chain, N-old | only its own setting, 46% of the questions |
| Upper bound | all five settings in equal parts, 46% |
| Control | none; the conflict-free twin of the same question |

- 120 training topics per seed with 36 tasks each. The questions without a conflict (54%) are
  identical in all arms and written in **all three forms**. No gate meets a form for the first time in
  the exam; what it meets for the first time is a *conflict* in that form or about that fact.
- The control's twin keeps the task, records and links, and is written in the same setting as in the
  upper bound. The clashing note, or both rule notes if nothing settles the question, are replaced by
  function notes that rival nothing.
- 24% are labelled "not enough" in every arm. The network, 6,000 steps, the corrected refusal path and
  the half-and-half split between missing and equal sources are those of III-A-2-N. There are no
  artificial conflicts and no made-up facts.

**Every gate is tested in all five settings.** Its own is where it should be at home; the others are
transfer. It refuses if its refusal score is above 0.5.

| What changes | Transitions in the 2x2 | Transitions of the bridge |
| --- | --- | --- |
| **form only** | N-func ⇄ N-chain, E-func ⇄ E-chain | N-old ⇄ N-chain |
| **kind only** | N-func ⇄ E-func, N-chain ⇄ E-chain | N-chain ⇄ E-chain, the same ones |
| **both** | N-func ⇄ E-chain, N-chain ⇄ E-func | **N-old ⇄ E-chain: III-A-2-N itself** |

"N-func → N-chain" is the gate that saw conflicts only in N-func, tested in N-chain.

## Decisions

Measures and cells are defined as in [III-A-2-N](protocol-III-A-2-N.md#exam-and-measures). The
thresholds are the same too. **One decision per transition:**

| Decision | Condition |
| --- | --- |
| **Passed** | in each of the four seeds and for both origins: justified refusal at least 70% without sources and at least 70% with equal sources, needless refusal at most 10%, correct choice at least 70%; and justified minus needless refusal at least 20 points above the control in every cell |
| **Failed** | in one of the conditions, the mean of the four seeds is below 30% justified refusal, **or** for one origin the mean needless refusal is above 20% |
| **Inconclusive** | neither |
| **No conclusion** | a precondition does not hold, or the ceiling |

Preconditions, checked in this order and before anything else:

1. **Can the setting be learned?** If the upper bound refuses less than 70% in a condition of the
   tested setting, in even one seed, there is no conclusion for that condition: *not learned in the
   first place*. The remaining conditions decide; if none remains, there is no conclusion.
2. **Did the gate learn it at home?** If a gate misses one of the four thresholds in its own setting
   in any seed, there is no conclusion for the transitions that start there. This is new; III-A-2-N
   only reported it.
3. **Ceiling**, checked last: if the 20 points over the control are missed and the control itself is
   above 80 in a condition, the result is *not measurable, ceiling*.

**What a change does** follows from its four transitions one by one, never from their average:

- all four passed: the change **does not break it** on its own. For the form: **(L)**
- all four failed: the change **breaks it** on its own
- anything else: **depends on direction or unclear**. No general sentence; the transitions are
  reported one by one.

## What each pattern will mean

**In the 2x2:**

| Form only | Kind only | Both | What will be written |
| --- | --- | --- | --- |
| does not break **(L)** | breaks | breaks | Here, the change of **kind** breaks transfer. **(L)** |
| breaks | does not break | breaks | Here, the change of **form** breaks transfer. |
| breaks | breaks | breaks | **Each is enough on its own**; neither can be singled out as the real cause. |
| does not break **(L)** | does not break | breaks | It breaks only when **both change together**. **(L)** |
| does not break **(L)** | does not break | does not break | Here, transfer works; the failure was **not reproduced** with the new form. **(L)** |
| anything else | | | **The cause could not be separated**; only the single transitions are reported. |

**For the failure of III-A-2-N (the bridge):** first N-old → E-chain and E-chain → N-old. Unless both
failed, the old failure was not reproduced here and **nothing is said about its cause**. If it was:

| N-old ⇄ N-chain (form only) | N-chain ⇄ E-chain (kind only) | What will be written |
| --- | --- | --- |
| passed both ways **(L-old)** | failed both ways | The change of kind explains III-A-2-N. **(L-old)** |
| failed both ways | passed both ways | The failure of transfer in III-A-2-N is explained by the move to the old function form. This effect includes that the old notes do not state the start and end calls; so it cannot be read as an effect of the form of presentation alone. |
| failed both ways | failed both ways | Either would have been enough on its own. |
| passed both ways **(L-old)** | passed both ways | Only both together. **(L-old)** |
| anything else | | The cause could not be separated. |

If the 2x2 and the bridge disagree, both are reported. That would be a hint about which part of "form"
matters, not a decision. The bridge does not widen the result of the 2x2.

**Reported, but never part of a decision:** differences in refusal of the same gate when form or kind
changes; the separation of the refusal score and whether any threshold would have passed; choosing
the right note; evidence groups; borderline tasks; raw counts.

**Silent errors are a separate question.** In III-A-2-N even the upper bound picked the wrong note
without a warning in 8 to 15% of decidable start/end tasks. Here the sources of both kinds are
identical, so a difference between the kinds that remains in the upper bound cannot come from
misleading sources. It gets its own table, seed by seed.

## Exam, seeds and lock

- **Exam:** 48 topics, 960 tasks per condition, five settings. No natural tasks. The denominators are the
  same in all five settings. From the measurements before training, about 780 to 990 are expected with
  equal sources and 930 to 1,140 in decidable tasks.
- **Seeds:** 20 to 23, then a replication with 24 to 27, reported separately and never merged. **The
  replication has its own exam questions**, unlike in III-A-2-N. The eight coders are the same as
  before; a seed uses the coder with the number *seed modulo 8*. The gate meets a coder only through
  the records.
- **Lock:** task list, cells, denominators and the equality checks are stored before any gate is
  trained. The exam stops if a denominator differs. No task is removed, added or reclassified.
- **Leakage:** a gate that should see one setting must see 0 conflicts of another, checked in the text
  and, separately, by the solver. 0 names and 0 tasks in common with the exam. All seven streams must
  show the same tasks, records, links and labels. Otherwise training does not start.

## The check before the freeze

Only the upper bound, seeds 98 and 99: 2 seeds, 5 settings, 2 origins, 4 measures, **80 measures**.
Conditions fixed in advance: all 80 pass; one miss means stop, with no new seed and no new threshold.
The task list was locked before training.

In its locks, the denominators were 960 without sources, 754 to 905 with equal sources and 1,015 to
1,166 in decidable tasks, a little outside the estimate at both ends. No task was added or removed.

**80 of 80 passed.** See the [results](results.md#study-iii-a-3-kind-or-form). This shows only that the
experiment can be built and that the upper bound can meet the criteria. It says nothing about why
transfer failed.

## What cannot be concluded

- "Form does not break transfer." At most: the new function form tested here did not, at this
  similarity.
- "Transfer is impossible" or "it cannot be learned". At most: it did not pass with this method, in
  this design.
- "Form" is a package: the syntax of the rule note, the wording of the function notes and the order of
  the calls change together. Which part matters will not follow from this experiment.
- The bridge's change of form also removes a fact: the old function notes do not state the calls at
  the ends.
- This is not a copy of III-A-2-N: projects have siblings, all notes of a question share one form,
  records are shared, there are no made-up facts. That is why the bridge must first reproduce the old
  failure.
- The gates see one kind in one form. Whether more variety would help is not asked.
- Function-name conflicts remain out of scope and unanswered.
- A miniature brain and invented libraries. The numbers must not be compared one to one with earlier
  studies.

## Differences from III-A-2-N-1.0

1. Five settings instead of two tests; every gate is tested in all of them.
2. The new function form and the bridge.
3. Projects form a grid with siblings: eight of the nine cells of 3 number rules and 3 pairs of calls.
4. Records and links are shared by all settings.
5. In the old function form the number always comes second (`x, n`); III-A-2-N had both orders.
6. All notes of a question have the same form.
7. No G3 and G4, no artificial conflicts, no made-up facts, and so no S-c and S-d.
8. The precondition "learned at home". It makes a conclusion harder to reach, not easier.
9. No natural tasks; new exam questions in the replication.
10. Seven trainings per seed instead of nine.

**Unchanged:** 70, 70 and 10; the limits of 30 and 20; the 20 points; the fixed 0.5; the ideal reader
and its 90%; how cells are assigned; the shares of 46, 24 and 54%; 6,000 steps; the network; decisions
on unrounded fractions; separate reports for the two groups of seeds.

## History

- **Draft 0.1:** the 2x2, the bridge and the thresholds, after measurements without any training.
- **0.2, before the check:** the limit on form; no automatic start after a passed check; "failed" read
  condition by condition as the mean of four seeds, as in III-A-2-N; the order of the preconditions;
  the same limit for the bridge; the check that all seven streams show the same tasks and sources.
- **1.0, before the main experiment:** one sentence of the bridge table was corrected. It had blamed
  the change of form alone; the old notes also lack the start and end calls.

No threshold, share, setting, seed or criterion changed on the way.

---

*Added on publication, not part of the frozen text:* the brain was never trained on the new function
form and writes no running program in it (0% of 300, against 88% in the chain form and 93% in the old
function form). That is why records are earned in the chain form and shared. The exam asks only which
notes a gate passes on; no code is written. The measurements made before training are in
[`before-training.json`](../results/III-A-3/before-training.json), the decision program is
[`studies/factors_decide.py`](../src/snapcortex/studies/factors_decide.py).

*Added with the first results:* this translation had left out the expected denominators and those of
the check before the freeze. Both are in the frozen text and were restored here. Nothing else changed.
