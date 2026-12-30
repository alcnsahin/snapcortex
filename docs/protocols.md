# Protocols

What was asked, and what would count as an answer. The criteria below were fixed before the final
runs of each study and were not changed afterwards. This page is a translation and condensation of
the working protocols, which were written in Turkish.

Two honest qualifications:

- This is not a formal pre-registration with an outside registry. The dates are ours. From
  III-A-2-N on, a protocol is published in this repository before the results are known.
- Small pilot runs had been seen before the criteria of Studies I and II were fixed. Pilot seeds
  were never used in the results.

**Rules for all studies.** An answer counts as a success only if the written code is run and gives
the right output on six inputs. Exam libraries have names that never occur in training. Criteria
that say "in all seeds" are checked seed by seed, never on an average. A result that meets neither
column is called *inconclusive*. Anything measured beyond the protocol is marked *exploratory*.
From Study III on, seeds 0 to 3 are a first test and seeds 4 to 7 an independent replication,
carried out whatever the first result was and always reported separately.

## Study I: plug-in packs (I-1.0, 27 December 2026)

*How far can the internal record of a topic shrink with limited loss of meaning, and can it be used
again in another session?* 24 topics from four seeds, each with 5 libraries and 80 notes.

| Claim | Supported if |
| --- | --- |
| I-a. A topic shrinks with little loss of meaning | the median size is at least 10 times smaller and average success at most 5 points worse, on the same 100 tasks per topic |
| I-b. A pack works in a separate session | at least 20 of 24 packs, opened from the file alone, are at most 10 points worse than the full record |
| I-c. Looking at outcomes brings the gain | at the same or a smaller size, the search that undoes harmful changes is at least 20 points better than one with equally many trials that never looks |
| I-d. A program carries over to another topic | a program written with pack A and run with pack B keeps at least 80% of its success; ordinary code keeps less than 5% |
| I-e. A pack is smaller than plain text | pack plus alphabets take fewer bytes than the notes as text (not expected to hold) |

## Study II: growing language (II-1.0, 27 December 2026)

*Can the model derive new signs, carried in a pack, for a topic its alphabet cannot express, without
any change to the brain?* Two kinds of libraries: an unseen **notation** (`x >> f()`) and an unseen
**combination** of familiar traits. Four seeds, 80 new tasks each.

| Claim | Supported if |
| --- | --- |
| II-a. New signs bring a new ability | at least 20 points gain in all four seeds; signs learned from shuffled examples gain less than 10 |
| II-b. They work in another topic of the same kind | at least 15 points gain in three of four seeds |
| II-c. They do not disturb old topics | on the 24 old packs, at most 3 points worse while plugged in; identical answers after removal |
| II-d. They work with notes recalled by the network | at least 20 points gain in all four seeds |

## Study III-C: conflict training (III-1.0, 27 December 2026)

*Can the brain learn to handle contradicting notes, and the limits of its own knowledge?*

Four arms continue training from the same coder for 3,000 steps on the same tasks in the same order.
A quarter of the examples is unanswerable in every arm; only the kind of conflict differs.

| Kind of example (%) | C0 | C1 | C1-function | C1-rule |
| --- | --- | --- | --- | --- |
| clean | 75 | 37.5 | 37.5 | 37.5 |
| a needed note is missing | 25 | 12.5 | 12.5 | 12.5 |
| function conflict, resolvable / unresolvable | 0 / 0 | 18.75 / 6.25 | 37.5 / 12.5 | 0 / 0 |
| rule conflict, resolvable / unresolvable | 0 / 0 | 18.75 / 6.25 | 0 / 0 | 37.5 / 12.5 |

The exam has 48 new topics with 20 tasks each, every task in all six conditions, always with five
notes. The project's name is hidden everywhere, because it would give the right library away. A
*forced* score ignores refusals and shows what was chosen; a *free* score applies them.

- **Selection accuracy**: of the answers that follow one side of a conflict, the share that follows
  the right side.
- **Knowledge of limits**: refusals on unresolvable tasks minus refusals on their resolvable twins.
  Guessing, always refusing and refusing at every conflict all score 0.

| Claim | Supported if | Not supported if |
| --- | --- | --- |
| **C-a (main).** Choosing the right rule can be learned | C1 beats C0 on resolvable rule conflicts by at least 20 points, with selection accuracy of at least 70%, in all seeds | the mean gain is below 10 points, or the interval of selection accuracy includes 50% |
| C-b. Training alone is enough | C1 is at most 10 points worse on resolvable rule conflicts than on clean tasks | more than 20 points |
| C-c. It costs nothing | C1 is at most 3 points behind C0 on clean tasks and on the 24 old packs, with at most 5% needless refusals | more than 6 points, or more than 10% |
| C-d1. Function training transfers to rules | at least 15 points and 65% selection accuracy in all seeds | mean gain below 5 points |
| C-d2. Rule training transfers to functions | at least 10 points in all seeds | mean gain below 3 points |
| C-e. The brain learns its limits | knowledge of limits of C1 is at least 50 in all seeds | mean below 20 |
| C-f. Knowledge of limits transfers | at least 30 in both directions in all seeds | mean below 10 in either direction |

C-f would show transfer of a learned limit *in this setting*. It would not show general awareness of
what one does not know.

## Study III-A-1.0: the gatekeeper (28 December 2026)

*Can a gate improve decisions with information the brain cannot use by itself? Under which
conditions, and why?* The brains are the C1 coders of III-C, unchanged. With and without the gate,
the same brain gets the same questions in the same order.

Eleven gates share size, starting weights and training questions; only what they can see differs.
The main gate sees notes, records and links. It never sees the project's name or the tag.

The exam has 48 new topics with 20 tasks each in 17 conditions, and a *natural* exam: 1,200 tasks
on the 24 packs of Study I, with the notes and links the packs' own networks bring. Outdated notes
come at three levels, succeeding about 5%, 30% and 50% of the time; the levels are never averaged.
The refusal threshold is set once on 12 separate topics, so that 3% of answerable questions are
refused there.

| Claim | Supported if | Not supported if |
| --- | --- | --- |
| **A-a (main).** The gate improves decisions (natural exam) | in every seed: success at least 10 points higher, silent errors at least 4 points lower, needless refusals at most 5%, and selection accuracy on foreign rules and functions at least 70% | mean gain below 3 points, or drop in silent errors below 1 point, or needless refusals above 10% |
| A-b. Learning is needed | at least 3 points more success and 3 points fewer silent errors than keeping the largest linked group, with and without the brain's own signal | either mean difference below 1 point |
| A-c1. The tag exposes foreign notes (control) | at least 25 points more forced success than notes alone, selection accuracy at least 70%, and at most 5 points gain on conflicts it cannot solve | mean gain below 10 points |
| A-c2. The record exposes outdated notes (one decision per level) | as A-c1 | as A-c1 |
| A-c3. Links expose foreign notes | as A-c1 | as A-c1 |
| A-d. The gate knows its limits | refusals without sources minus refusals with sources, at least 50 at every level in all seeds | mean below 20 at any level |
| A-e. Knowledge of limits transfers to an unseen kind of conflict | at least 30, in both directions, at every level, in all seeds | mean below 10 in any of them |
| A-f. The brain's inner state helps | at least 10 points in all seeds | mean below 3 points |
| A-g. It costs nothing | at most 3 points loss on clean tasks and at most 2% of needed notes lost | mean loss above 6 points or 5% |

**The exam is invalid** if a brain's weights change, twins share a batch, arms see different
questions, or a gate finds the right note better than chance in a conflict that only a source hidden
from it could settle.

## Study III-A-1.1: missing sources (28 December 2026)

*Can the gate use a note whose source is unknown without treating it as wrong, and still refuse when
the question really cannot be answered?*

III-A-1.0 had shown needless refusals when sources were missing. One reason was a flaw in its
design: "links unknown" looked the same to the gate as "no links", which is typical of foreign
notes. Two remedies are tested alone and together:

| Arm | "Unknown" shown as its own state | Sources hidden at random in training |
| --- | --- | --- |
| E0, the gate of III-A-1.0 | no | no |
| E1 | yes | no |
| E2 | no | yes |
| **E3 (main)** | yes | yes |

The exam is new: 48 topics in 32 source conditions, and 1,200 natural tasks at six levels: all
sources known; 10%, 25% or 50% of the notes without any; no records but links (the state of the
published packs); none at all. A refusal is *needless* if the ideal reader could have answered with
the sources that are visible.

| Claim | Supported if | Not supported if |
| --- | --- | --- |
| **K-a (main; 10% and 25% separately).** E3 still helps | in every seed: success at least 10 points higher than without a gate, silent errors at least 4 points lower, needless refusals at most 5%, **and** at least 70% refusals in each of the four conflicts without any source | mean gain below 3 points, or drop in silent errors below 1 point, or needless refusals above 10%, or a mean below 50% in one of the four conflicts |
| K-b. With half the sources missing | as K-a, with a gain of at least 5 points | as K-a, with 2 points |
| K-c. With no records at all | as K-a | as K-a |
| K-d. No cost where sources are known | at most 2 points less success and 1 point more silent errors than E0; at most 3 points loss on clean tasks | mean loss above 6 points on clean tasks or above 4 against E0 |
| K-e. One known source is used (12 decisions) | where the ideal reader is sure: selection accuracy at least 70% and refusals at most 10% | mean selection accuracy below 60% |
| K-f1. The representation was a cause | at 25%, E1 refuses needlessly at least 10 points less than E0 | mean difference below 3 points |
| K-f2. Training teaches when to refuse | without sources, E3 refuses at least 10 points more than E1 | mean difference below 3 points |

K-g reports, without a threshold, justified refusals, needless refusals and coverage on natural
tasks at every level.

**A correction made before the runs.** The 5-point criterion of K-b was chosen because an early
estimate put the best possible gain at 11 to 13 points. The estimate was wrong; the ceiling is about
16 to 19 points, so 10 points would have been a fair bar. The criterion stayed at 5, and the results
state whether 10 was reached as well.

## Study III-A-2: an unseen kind of conflict (28 December 2026, closed at its check)

*Can the gate recognise that nothing settles a question in a kind of conflict it never saw?* One of
three kinds (number rule, start/end call, function name) was to be left out of training at a time.
The arms, thresholds and leakage checks were those of III-A-2-N below, with two differences: the
main claim was read from the arm with artificial conflicts, and the refusal threshold came from
tuning questions about the kinds seen in training.

The main experiment was allowed to start only if a gate trained on **all three** kinds passed every
measure in two fresh seeds: justified refusal at least 70%, correct choice at least 70%, needless
refusal at most 10%, in each of 24 cells and measures per seed. One miss meant no freeze, no looser
threshold and no third seed. It missed three, so the study was closed. See the
[results](results.md#study-iii-a-2-an-unseen-kind-of-conflict).

## Study III-A-2-N: near transfer (28 December 2026)

The same question, narrowed to the two kinds that share one form of note. Its protocol has
[its own page](protocol-III-A-2-N.md), published while the first seeds were running and before any
result was reported. See the [results](results.md#study-iii-a-2-n-near-transfer)
of both groups of seeds.

## Study III-A-3: kind or form? (29 December 2026)

*What broke the transfer in III-A-2-N: the new kind of conflict, the new form of library, or both?*
Two kinds and two forms are varied independently, with tasks and sources kept identical, and a fifth
setting connects them to the old study. The protocol has [its own page](protocol-III-A-3.md),
published while the first seeds were running and before any result was reported. It also fixes the sentence
that will follow from every pattern of results. The programs are here too; see
[how to follow the study](reproduce.md#5-follow-study-iii-a-3). The
[results](results.md#study-iii-a-3-kind-or-form) hold both groups of seeds, 20 to 23 and 24 to 27.

## Study III-B: learned hints (29 December 2026, closed at its check)

*Can a hint learned from its own mistakes make the gate refuse when its sources do not settle a
question? And can it do so when the hint is written differently, or gone?*

Unlike III-A-2-N and III-A-3, this protocol was **not published before its check**; it appears here
together with the failed result. Thresholds, seeds, arms, tasks and programs had been locked in the
private research repository before any planned seed ran.

**Starting point.** Hints need room to help. In III-A-3, a hint could have corrected only 3.2% and
3.8% of the questions of the gates that transfer. The gate trained in N-old has room: in the four
settings of the 2x2 it refused in 0 to 77% of the cases where it should, although a simple linear
reader of its internal state tells "enough" from "not enough" with an AUC of 93 to 99%. (Both numbers
from before the study come from side analyses that are not in this release.) The choice explains
nothing about *why* the old form is hard.

**The hint.** 64 numbers, added to the gate's internal state of every rule note, whether or not there is
a conflict. They are the same in every question and cannot carry an answer or a source. The gate's
128 directions are split at random by seed: the *first writing* of a hint uses one half, the *second
writing* the other. The gate itself never changes, and without the hint its answers must be
identical.

**Learning.** The frozen gate is asked about 60 new topics in one setting, the lesson. A notebook takes 1,500
mistakes and 1,500 right answers, half of those with a conflict and half without. Questions whose sources
support the wrong note stay out. Then 2,000 steps with the loss of III-A-3 and a learning rate of
0.01, chosen before any result.

**Planned, never run.** Stage 1: does a hint learned in one setting work in the other three (12
transitions)? Stage 2: the gate practises on its own hinted decisions, without ever seeing a right
answer, and is then asked with the hint, with the other writing and without any; two matched arms practise
with a random hint and with none. The thresholds were those of III-A-3, with at least 20 points more than both
comparison arms and at most 2 points lost on questions without a conflict. A limit was fixed in
advance: even success without the hint would not have shown that the hint *caused* transfer,
because III-A-3 had already found transfer without hints.

**The check that decided.** Seeds 100 and 101; eight hints per seed, each asked in its own lesson only, and the
gate without a hint in N-old; two origins and four criteria each: 144 measures. Justified refusal at least 70% without a source
and with equal sources, correct choice at least 70%, needless refusal at most 10%, not rounded. One
miss closes the version, with nothing loosened. Passing would only have shown that a hint can be
learned where it is taught. Eight measures failed; see the [results](results.md#study-iii-b-learned-hints).

## Statistics

Topics and seeds are the units, not tasks. Differences are paired within a topic and averaged per
seed. Two 95% intervals are computed, one over seeds (Student's t) and one over topics (bootstrap,
10,000 draws), and the **wider** one is reported. The criteria themselves look at every single seed.
See [`statistics.py`](../src/snapcortex/studies/statistics.py).
