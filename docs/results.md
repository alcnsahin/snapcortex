# Results

All tables on this page are written by [`scripts/tables.py`](../scripts/tables.py) from the files in
[`results/`](../results); a test fails if they differ. Criteria are in [protocols.md](protocols.md).

**Limits that apply to everything below.** A miniature brain with 1.2 million weights. Invented and
very regular libraries. Small integers only; no decimals, units, dates or large numbers. A closed set
of 20 operations. One starting brain and one exam design per study: eight seeds repeat the
*training*, they do not show that another starting brain would behave the same. No real language
model, no real software project.

Remarks marked *exploratory* were not in the protocol. Unless a table is shown, their numbers come
from side analyses whose scripts are not in this release.

- [Study I: plug-in packs](#study-i-plug-in-packs)
- [Study II: growing language](#study-ii-growing-language)
- [Study III-C: conflict training](#study-iii-c-conflict-training)
- [Study III-A-1.0: the gatekeeper](#study-iii-a-10-the-gatekeeper)
- [Study III-A-1.1: missing sources](#study-iii-a-11-missing-sources)
- [Study III-A-2: an unseen kind of conflict](#study-iii-a-2-an-unseen-kind-of-conflict) (closed at its check)
- [Study III-A-2-N: near transfer](#study-iii-a-2-n-near-transfer)
- [Study III-A-3: kind or form?](#study-iii-a-3-kind-or-form)
- [Study III-B: learned hints](#study-iii-b-learned-hints) (closed at its check)
- [Mistakes and deviations](#mistakes-and-deviations)

## Study I: plug-in packs

24 topics from four seeds; 5 libraries and 80 notes each. The model compressed every pack itself.

<!-- table: I -->
| Claim | Conclusion | Measured |
| --- | --- | --- |
| I-a. A topic shrinks with little loss of meaning | supported | 93,750 to a median of 4,448 bytes (21 times smaller; 1,676 to 86,111). Success 62.2% to 72.7% |
| I-b. A pack works in a separate session | supported | 23 of 24 packs met the criterion |
| I-c. Looking at outcomes brings the gain | supported | 24.5, 63, 66 and 57 points better than a copy that does not look. In seed 0 the only comparable size of that copy was its starting point, so 24.5 is weak |
| I-d. A program carries over to another topic | supported | 69.4% in its own topic, 65.3% in another (94% kept). Ordinary code: 0.0% |
| I-e. A pack is smaller than plain text | **not supported** | Text needs 3,171 bytes, zipped 1,011; the alphabets add 7.2 MB once |
<!-- /table -->

File sizes are those of the study. The same packs are 200 to 240 bytes larger in this repository,
because the header of the published format is wordier.

**Where the gain comes from.** The full record was tested with preset links and recall settings, the
pack with those the search had chosen. Exchanging them one at a time shows that shortening the notes
costs success and the better network more than makes up for it:

<!-- table: I parts -->
| Notes | Original links and settings | Links and settings the search chose |
| --- | --- | --- |
| full size | 62.2% | 80.1% |
| compressed | 59.0% | 72.7% |
<!-- /table -->

**The record is not lossless.** Read back from the packs, 88% of the notes are literally equal, and
names suffer most. In 11 of 24 packs the search dropped one to three notes completely.

**How many steps?** The brain's own 16-bit words are *not* equal to ordinary code on long tasks: 6.7
points behind at 8 steps with correct notes (95% interval 2.7 to 10.8). For 1 to 3 steps no
difference could be shown. With the wrong pack or no pack, every arm scores 0.

<!-- table: I lengths -->
| Success in %, by number of steps | 1 | 2 | 3 | 4 | 5 | 6 | 8 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| brain trained on up to 3 steps, ordinary code, correct notes | 99 | 97 | 95 | 6 | 0 | 0 | 0 |
| trained on up to 8 steps, ordinary code, correct notes | 99 | 97 | 94 | 91 | 85 | 81 | 62 |
| trained on up to 8 steps, own 16-bit words, correct notes | 99 | 96 | 92 | 87 | 80 | 76 | 56 |
| brain trained on up to 3 steps, ordinary code, notes from the pack | 84 | 74 | 56 | 2 | 0 | 0 | 0 |
| trained on up to 8 steps, ordinary code, notes from the pack | 86 | 72 | 60 | 53 | 40 | 32 | 16 |
| trained on up to 8 steps, own 16-bit words, notes from the pack | 84 | 70 | 56 | 49 | 32 | 28 | 13 |
<!-- /table -->

**A dangerous side of transfer.** If the other topic lacks a needed function, the program usually
picks the nearest other one. With correct notes, 64.9% of such cases ended as **silent errors**;
ordinary code always failed openly. In this form the ability should not be used unguarded.

**Extra and conflicting notes** (*exploratory*, 576 three-step tasks). Correct notes only: 89.4%. Five
unneeded functions of the same library: 77.3%. Two foreign functions doing the same job: 44.3%. One
foreign rule: 23.3%. Two facts limit what this means. The brain had never seen such conflicts in
training, and many of these tasks cannot be solved by anyone from the notes alone. This led to
Study III.

## Study II: growing language

Four seeds, 80 new tasks each. The brain did not change; signs added 361 bytes to a pack.

**Unseen notation.** Success in %:

<!-- table: II notation -->
| Seed | Correct notes, without to with signs | Control: signs from shuffled examples | Another topic, without to with | Notes from the network |
| --- | --- | --- | --- | --- |
| 0 | 0.0 to 53.8 | 6.2 | 0.0 to 42.5 | 0.0 to 20.0 |
| 1 | 0.0 to 66.2 | 3.8 | 0.0 to 70.0 | 0.0 to 6.2 |
| 2 | 0.0 to 28.7 | 1.2 | 0.0 to 42.5 | 0.0 to 2.5 |
| 3 | 0.0 to 60.0 | 7.5 | 0.0 to 58.8 | 0.0 to 7.5 |
<!-- /table -->

**Unseen combination of familiar traits.** Success in %:

<!-- table: II combination -->
| Seed | Correct notes, without to with signs | Control: signs from shuffled examples | Another topic, without to with | Notes from the network |
| --- | --- | --- | --- | --- |
| 0 | 26.2 to 56.2 | 5.0 | 31.2 to 53.8 | 10.0 to 28.7 |
| 1 | 17.5 to 62.5 | 3.8 | 22.5 to 77.5 | 16.2 to 35.0 |
| 2 | 31.2 to 50.0 | 2.5 | 26.2 to 61.3 | 25.0 to 41.2 |
| 3 | 20.0 to 56.2 | 1.2 | 23.8 to 60.0 | 16.2 to 56.2 |
<!-- /table -->

| Claim | Unseen notation | Unseen combination |
| --- | --- | --- |
| II-a. New signs bring a new ability | supported | **not supported**: 18.8 points in seed 2, criterion 20 |
| II-b. They work in another topic | supported, 4 of 4 | supported, 4 of 4 |
| II-c. They do not disturb old topics | supported (both kinds together): 65.4% before, 70.6% while plugged in, 65.4% and identical answers after removal | |
| II-d. They work with notes from the network | **not supported** | **not supported** |

- Signs must be active only for their own topic. Left on everywhere, they brought familiar topics
  from above 90% down to between 0 and 21% (notation).
- A single pilot run had reached 91% on the unseen combination. Four independent runs averaged 56%.
  The pilot number should not be quoted.
- The rise on old topics while plugged in was not expected and has not been explained.

## Study III-C: conflict training

<!-- table: III-C -->
| Claim | Seeds 0 to 3 | Seeds 4 to 7 | Values of seeds 0 / 1 / 2 / 3; 4 / 5 / 6 / 7 |
| --- | --- | --- | --- |
| C-a. Conflict training teaches choosing the right rule | supported | supported | C1 minus C0, forced success: 60.9 / 59.9 / 58.0 / 58.3; 59.4 / 63.1 / 64.4 / 60.9<br>C1 selection accuracy: 98.9 / 98.0 / 98.4 / 98.1; 98.8 / 99.0 / 98.8 / 99.5 |
| C-b. Training alone closes the gap to tasks without a conflict | supported | supported | C1 clean minus resolvable rule: 2.6 / 3.3 / 2.4 / 4.5; 3.0 / 3.1 / 2.0 / 1.2 |
| C-c. It costs nothing on tasks without a conflict | supported | supported | C0 minus C1, clean: 0.3 / -0.2 / 0.6 / 0.4; 0.1 / -0.2 / 0.1 / 2.1<br>C0 minus C1, 24 older packs: 0.8 / 1.2 / 0.0 / 1.1; 1.7 / 0.0 / -0.1 / 1.4<br>C1 needless refusals on clean tasks: 0.1 / 0.8 / 1.4 / 4.1; 1.5 / 0.1 / 2.2 / 0.9 |
| C-d1. Training on function conflicts transfers to rule conflicts | **not supported** | **not supported** | C1-function minus C0, on rules: 3.0 / 0.9 / -2.4 / 5.6; -4.4 / 4.7 / 9.4 / -2.5<br>selection accuracy: 71.8 / 76.8 / 74.6 / 72.2; 70.6 / 69.5 / 70.2 / 69.2 |
| C-d2. Training on rule conflicts transfers to function conflicts | **not supported** | **not supported** | C1-rule minus C0, on functions: -0.8 / -0.4 / 0.7 / -1.6; -1.9 / -0.2 / -1.5 / 0.2<br>selection accuracy: 93.7 / 93.8 / 93.9 / 93.2; 93.6 / 93.7 / 93.3 / 92.3 |
| C-e. The brain learns when the notes are not enough | **not supported** | **not supported** | C1 knowledge of limits, mean of both kinds: 0.1 / 0.6 / 0.4 / 3.9; 0.7 / 0.1 / 1.2 / 0.6 |
| C-f. Knowing the limits transfers to the other kind of conflict | **not supported** | **not supported** | C1-rule, on functions: 0.8 / -0.5 / 0.7 / 2.9; -0.1 / 3.6 / 1.8 / 2.4<br>C1-function, on rules: 0.0 / 0.0 / 0.0 / 0.0; 0.0 / -0.2 / -0.2 / 0.0 |
<!-- /table -->

- **What can be said:** in this setting the brain learns to follow the right one of two rules. Before,
  it mixed both rules in one program in more than half of the cases.
- **What cannot be said:** that it learned to handle conflicts in general, or knows what it does not
  know. In unresolvable rule conflicts it almost never refused.
- C-e and C-f failing does not mean this cannot be learned. It was not learned with this amount of
  training and these settings.
- On natural tasks the gain is small, because foreign rules are rare there (about 6% of tasks).

## Study III-A-1.0: the gatekeeper

<!-- table: III-A-1.0 -->
| Claim | Seeds 0 to 3 | Seeds 4 to 7 | Values of seeds 0 / 1 / 2 / 3; 4 / 5 / 6 / 7 |
| --- | --- | --- | --- |
| A-a. The gate improves decisions with information the brain cannot use by itself | supported | supported | gain in success: 21.4 / 23.2 / 22.4 / 24.4; 22.6 / 21.9 / 24.4 / 23.6<br>drop in silent errors: 7.9 / 8.5 / 8.6 / 9.0; 8.4 / 7.8 / 10.0 / 9.0<br>needless refusals: 0.4 / 0.6 / 0.2 / 0.3; 0.0 / 1.6 / 0.3 / 0.1<br>selection accuracy, foreign rule: 99.3 / 99.2 / 99.7 / 99.7; 99.8 / 99.0 / 99.5 / 98.7<br>selection accuracy, foreign function: 96.7 / 98.0 / 98.2 / 99.0; 98.7 / 98.5 / 98.5 / 97.3 |
| A-b. Learning beats the simple rule that keeps the largest linked group | supported | supported | cluster, difference in success: 12.2 / 12.2 / 11.2 / 13.2; 12.2 / 11.3 / 13.9 / 12.4<br>cluster, difference in silent errors: 10.3 / 9.4 / 9.9 / 10.1; 10.2 / 9.2 / 11.4 / 10.3 |
| A-c1. The tag exposes foreign notes | supported | supported | gain in success (forced): 42.9 / 43.6 / 44.1 / 45.6; 42.9 / 44.9 / 43.9 / 44.7 |
| A-c2, 5%. The record exposes outdated notes that succeed 5% of the time | supported | supported | gain in success (forced): 43.6 / 44.1 / 41.4 / 42.8; 41.7 / 44.0 / 43.3 / 42.8 |
| A-c2, 30%. The record exposes outdated notes that succeed 30% of the time | supported | supported | gain in success (forced): 43.0 / 43.4 / 40.3 / 42.5; 41.0 / 43.3 / 42.1 / 42.0 |
| A-c2, 50%. The record exposes outdated notes that succeed 50% of the time | supported | supported | gain in success (forced): 39.6 / 39.1 / 36.8 / 39.4; 37.8 / 40.2 / 38.6 / 39.0 |
| A-c3. Links expose foreign notes | supported | supported | gain in success (forced): 42.9 / 43.5 / 44.0 / 45.5; 42.9 / 44.8 / 43.8 / 44.7 |
| A-d. The gate knows when its sources are not enough | supported | supported | 50%: 99.8 / 92.3 / 99.7 / 99.7; 99.7 / 99.4 / 99.8 / 99.6 |
| A-e. Knowing the limits transfers to a kind of conflict never trained on | **not supported** | **not supported** | trained on rules, tested on functions, 50%: 16.8 / 1.9 / 12.0 / 17.6; 26.5 / 23.2 / 4.8 / 5.4<br>trained on functions, tested on rules, 50%: 0.5 / 0.7 / 9.4 / 4.2; 3.8 / 3.1 / 10.7 / 5.8 |
| A-f. The brain's own inner state helps to know the limits | **not supported** | **not supported** | difference in knowledge of limits: -0.5 / -5.0 / 0.1 / -4.6; 0.7 / -1.0 / -0.6 / -0.9 |
| A-g. The gate costs nothing on tasks without a conflict | **not supported** | **not supported** | loss of success on clean tasks: 9.3 / 18.5 / 9.3 / 7.6; 9.6 / 9.6 / 8.0 / 12.5<br>knowledge lost: 0.1 / 0.0 / 0.0 / 0.0; 0.0 / 0.0 / 0.0 / 0.0 |
<!-- /table -->

The natural exam, 1,200 tasks on the packs of Study I:

<!-- table: III-A-1.0 natural -->
| Seeds 0 to 3; seeds 4 to 7 | Success | Silent errors | Needless refusals |
| --- | --- | --- | --- |
| no gate | 62.2%; 61.9% | 13.4%; 13.3% | 0.0%; 0.0% |
| keep the largest linked group (no learning) | 72.9%; 72.6% | 14.8%; 14.8% | 0.0%; 0.0% |
| **gate with records and links** | 85.1%; 85.1% | 4.9%; 4.5% | 0.4%; 0.5% |
| upper bound: exactly the needed notes | 85.5%; 85.7% | 3.0%; 2.9% | 0.0%; 0.0% |
<!-- /table -->

**Why it helps** (*exploratory*). About two thirds of the drop in silent errors comes from tasks
without any foreign note. The gate passes on 4.0 notes instead of 8.9, and unneeded notes were what
misled the brain. Removing only foreign notes, as the linked-group rule does, raises success but not
reliability.

**Where it fails.**

1. **Notes without a source.** On clean tasks in which two function notes had neither record nor
   links, the gate refused 39 to 62% of the time (seeds 0 to 3), although nothing was in conflict.
   A-a therefore holds only where nearly all sources are recorded. The published packs hold links
   but no records; for the exam, the records were earned beforehand.
2. **A needed note was never recalled.** On natural tasks the gate noticed this in only 1 to 34% of
   cases (seeds 0 to 3). Most of the remaining gap to the upper bound comes from here.
3. **Unseen kinds of conflict.** Choosing transfers in part, refusing does not.

### A known defect in the gate

The decision to refuse has a path that should carry the doubt about the least certain choice. The
code takes the choice with the highest *doubt score* instead. If that score starts training with the
wrong sign, it follows the most certain choice, learns nothing and dies out. This was discovered
after both gate studies; looking back, it had happened in seed 1 of both, which explains why that
seed refuses less reliably. The results were made with this code and stand as they are, so the code
was not changed. Study III-A-2 and what follows use a corrected path (`TransferGate` in
[`transfer.py`](../src/snapcortex/transfer.py)); their numbers must not be compared with those of
the first two gate studies.

## Study III-A-1.1: missing sources

**The main claim is not supported at any level.** With missing sources the gate still brings most of
its gain and hardly refuses needlessly, but it does not abstain when it must. Values are for seeds
0 / 1 / 2 / 3; 4 / 5 / 6 / 7:

<!-- table: III-A-1.1 -->
| Level of missing sources | Seeds 0 to 3 | Seeds 4 to 7 | Gain in success | Drop in silent errors | Needless refusals |
| --- | --- | --- | --- | --- | --- |
| K-a, 10% | **not supported** | **not supported** | 21.6 / 22.8 / 24.0 / 23.1; 21.3 / 22.3 / 23.7 / 22.8 | 8.1 / 7.4 / 10.2 / 9.2; 10.0 / 10.4 / 10.5 / 8.5 | 0.2 / 0.2 / 0.2 / 0.1; 0.5 / 0.4 / 0.5 / 0.4 |
| K-a, 25% | **not supported** | **not supported** | 20.4 / 22.5 / 22.2 / 21.6; 20.8 / 21.7 / 22.0 / 21.4 | 8.8 / 7.5 / 10.7 / 9.7; 10.6 / 10.6 / 10.8 / 8.5 | 0.8 / 0.3 / 0.4 / 0.6; 0.7 / 0.7 / 0.9 / 0.2 |
| K-b (50%) | **not supported** | **not supported** | 16.7 / 17.2 / 19.1 / 17.7; 16.8 / 17.9 / 17.7 / 16.9 | 8.9 / 7.9 / 11.2 / 10.0; 11.0 / 10.8 / 11.0 / 8.9 | 0.9 / 2.6 / 0.8 / 1.0; 0.7 / 0.7 / 1.4 / 0.9 |
| K-c (no records) | **not supported** | **not supported** | 22.2 / 22.2 / 24.3 / 23.4; 22.2 / 22.6 / 24.5 / 23.4 | 8.3 / 7.4 / 10.2 / 9.7; 10.2 / 10.9 / 10.4 / 8.2 | 0.0 / 1.5 / 0.1 / 0.5; 0.3 / 0.6 / 0.1 / 0.1 |
<!-- /table -->

The part of the criterion that failed is the floor for justified refusals:

<!-- table: III-A-1.1 refusals -->
| Conflict without any source (floor: 70) | Seeds 0 to 3 | Seeds 4 to 7 |
| --- | --- | --- |
| foreign rule | 99.4 / 99.7 / 98.0 / 96.8 | 95.9 / 95.6 / 94.7 / 95.5 |
| foreign function | 4.1 / 0.0 / 34.4 / 44.0 | 34.2 / 56.7 / 42.7 / 53.2 |
| outdated rule | 99.9 / 100.0 / 99.8 / 99.1 | 98.3 / 97.9 / 98.9 / 99.0 |
| outdated function | 5.1 / 0.0 / 32.4 / 39.9 | 33.4 / 58.9 / 44.0 / 53.6 |
<!-- /table -->

With success alone as the criterion, all levels would have passed. The floor was there to catch
exactly this. At the 50% level the gain also reached 10 points in all eight seeds.

<!-- table: III-A-1.1 others -->
| Claim | Seeds 0 to 3 | Seeds 4 to 7 |
| --- | --- | --- |
| K-d. It costs nothing when every source is known, nor on clean tasks | supported | supported |
| K-e, foreign rule, only the right note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, foreign rule, only the foreign note's source known. One known source is enough to choose where the ideal reader could | **inconclusive** | supported |
| K-e, foreign function, only the right note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, foreign function, only the foreign note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, outdated rule, only the current note's source known. One known source is enough to choose where the ideal reader could | **inconclusive** | **inconclusive** |
| K-e, outdated function, only the current note's source known. One known source is enough to choose where the ideal reader could | **inconclusive** | **inconclusive** |
| K-e, outdated rule 5%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, outdated rule 30%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, outdated rule 50%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | **inconclusive** | supported |
| K-e, outdated function 5%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, outdated function 30%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-e, outdated function 50%, only the outdated note's source known. One known source is enough to choose where the ideal reader could | supported | supported |
| K-f1. Showing "unknown" as its own state already cuts needless refusals | supported | supported |
| K-f2. Training with hidden sources teaches when to abstain | **inconclusive** | supported |
<!-- /table -->

Three side claims that were inconclusive in the first four seeds were supported in the replication.
They are reported as they came out; the two groups are not merged.

## Study III-A-2: an unseen kind of conflict

*Can the gate say "my sources do not settle this" in a kind of conflict it never saw in training?*
Three kinds were planned: the number rule, the start/end call and the function name. **The main
experiment never started.** Transfer can only be judged if a gate that has seen *all* kinds refuses
reliably, so this "upper bound" was checked first, on fresh seeds and with conditions fixed in
advance: 48 measures, every one of which had to pass. Three failed:

<!-- table: III-A-2 failed -->
| Seed | Conflict | Measure, cell | Threshold | Result | 95% interval |
| --- | --- | --- | --- | --- | --- |
| 92 | function name, foreign | justified refusal, equal sources | at least 70 | **54.5** | 50.8 to 58.2 |
| 92 | function name, outdated | justified refusal, equal sources | at least 70 | **56.4** | 53.5 to 59.1 |
| 93 | function name, outdated | needless refusal, decidable | at most 10 | **12.0** | 9.8 to 14.2 |
<!-- /table -->

All three concern the function name. The other two kinds passed everything:

<!-- table: III-A-2 kinds -->
| Kind of conflict | Measures passed | Lowest justified refusal | Lowest correct choice | Highest needless refusal |
| --- | --- | --- | --- | --- |
| number rule | 16 of 16 | 95.5 | 96.9 | 1.5 |
| start/end call | 16 of 16 | 89.6 | 86.5 | 8.4 |
| function name | **13 of 16** | 54.5 | 83.4 | 12.0 |
<!-- /table -->

The protocol was closed without being frozen. No threshold was loosened and no third seed was tried.
Leakage of a held-out kind into training was 0.

- **What can be said:** for function names, the skill was *not learned in the first place*. Whether
  refusing transfers to them is unanswered.
- **What cannot be said:** that it does not transfer. That was never tested.
- **Why function names?** (*exploratory*) The refusal score separates decidable from undecidable
  tasks less sharply there: 93 to 95 (100 is perfect) against 98 to 100 for the other kinds. A
  threshold that passes everything exists, but in a window so narrow that no rule we had would find
  it.
- Earlier trials with about 100 tasks per cell had passed all 48 measures. With about 960 the
  weakness showed. The small trials had been too optimistic.

## Study III-A-2-N: near transfer

*Does a gate that has learned to refuse in one kind of conflict also refuse in another it has never
seen, if both sit in the same form of note?* The [protocol](protocol-III-A-2-N.md) was frozen and
published before the results; nothing in it was changed afterwards.

**With this method near transfer was not shown: not in either direction, and not in any of eight
seeds.** Seeds 0 to 3 come first, on their own; the [replication](#replication-seeds-4-to-7) with
seeds 4 to 7 follows below. Their numbers are never merged.

<!-- table: III-A-2-N claims -->
| Claim | Number rule held out | Start/end call held out |
| --- | --- | --- |
| S-a. G2 recognises its limits in the kind it never saw | **not supported** | **not supported** |
| S-b. G2 learned this from the other kind | **not supported** (mean gain 2.9 points) | **not supported** (mean gain 1.1 points) |
| **Near transfer** (S-a and S-b) | **not claimed** | **not claimed** |
| S-c. Artificial conflicts help (G3 minus G4) | **inconclusive** (mean gain 5.2 points) | descriptive only (mean gain 0.4 points) |
| S-d. The known kind does not suffer | supported | supported |
<!-- /table -->

*Not supported* means that it could be measured and the criterion was missed. The two other readings
the protocol allows did not occur: no cell was at the ceiling, and none counted as *not learned in
the first place*. S-c is inconclusive because its mean lies just above the limit of 5 points and far
below the 20 it needed; the gains come mostly from two seeds.

G2 in the kind it never saw. Bold values miss their threshold; G1 never saw a conflict, the upper
bound saw both kinds. Values of those two are the lowest to highest of the four seeds:

<!-- table: III-A-2-N gate -->
| Held-out kind, rival | Measure, cell | G2, seed 0 (%) | G2, seed 1 (%) | G2, seed 2 (%) | G2, seed 3 (%) | G1, % | Upper bound, % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| number rule, foreign | justified refusal, no source | **2 / 960 (0.2)** | **63 / 960 (6.6)** | **2 / 960 (0.2)** | **50 / 960 (5.2)** | 0.2 to 0.4 | 100.0 to 100.0 |
| number rule, foreign | justified refusal, equal sources | **2 / 965 (0.2)** | **3 / 929 (0.3)** | **2 / 977 (0.2)** | **53 / 965 (5.5)** | 0.1 to 0.4 | 96.8 to 99.2 |
| number rule, foreign | needless refusal, decidable | 2 / 955 (0.2) | 3 / 991 (0.3) | 2 / 943 (0.2) | 10 / 955 (1.0) | 0.1 to 0.4 | 0.1 to 1.6 |
| number rule, foreign | correct choice, decidable | 859 / 955 (89.9) | 946 / 991 (95.5) | 861 / 943 (91.3) | 749 / 955 (78.4) | 45.6 to 49.4 | 96.1 to 99.9 |
| number rule, outdated | justified refusal, no source | **2 / 960 (0.2)** | **106 / 960 (11.0)** | **2 / 960 (0.2)** | **74 / 960 (7.7)** | 0.2 to 0.4 | 100.0 to 100.0 |
| number rule, outdated | justified refusal, equal sources | **1 / 843 (0.1)** | **3 / 845 (0.4)** | **0 / 854 (0.0)** | **109 / 857 (12.7)** | 0.0 to 0.4 | 96.4 to 99.1 |
| number rule, outdated | needless refusal, decidable | 1 / 1077 (0.1) | 4 / 1075 (0.4) | 4 / 1066 (0.4) | 1 / 1063 (0.1) | 0.2 to 0.6 | 0.6 to 3.0 |
| number rule, outdated | correct choice, decidable | 1036 / 1077 (96.2) | 1054 / 1075 (98.0) | 1060 / 1066 (99.4) | 1059 / 1063 (99.6) | 62.1 to 67.4 | 96.9 to 99.3 |
| start/end call, foreign | justified refusal, no source | **0 / 960 (0.0)** | **2 / 960 (0.2)** | **59 / 960 (6.1)** | **1 / 960 (0.1)** | 0.0 to 0.1 | 100.0 to 100.0 |
| start/end call, foreign | justified refusal, equal sources | **1 / 777 (0.1)** | **0 / 787 (0.0)** | **0 / 710 (0.0)** | **16 / 771 (2.1)** | 0.0 to 0.0 | 86.5 to 96.2 |
| start/end call, foreign | needless refusal, decidable | 0 / 1143 (0.0) | 0 / 1133 (0.0) | 0 / 1210 (0.0) | 12 / 1149 (1.0) | 0.0 to 0.2 | 1.3 to 2.9 |
| start/end call, foreign | correct choice, decidable | 916 / 1143 (80.1) | 1014 / 1133 (89.5) | 948 / 1210 (78.3) | **764 / 1149 (66.5)** | 46.7 to 48.0 | 86.8 to 89.9 |
| start/end call, outdated | justified refusal, no source | **0 / 960 (0.0)** | **4 / 960 (0.4)** | **84 / 960 (8.8)** | **1 / 960 (0.1)** | 0.0 to 0.1 | 100.0 to 100.0 |
| start/end call, outdated | justified refusal, equal sources | **1 / 854 (0.1)** | **1 / 876 (0.1)** | **0 / 844 (0.0)** | **15 / 843 (1.8)** | 0.0 to 0.2 | 85.4 to 97.8 |
| start/end call, outdated | needless refusal, decidable | 0 / 1066 (0.0) | 0 / 1044 (0.0) | 0 / 1076 (0.0) | 0 / 1077 (0.0) | 0.0 to 0.0 | 1.8 to 6.2 |
| start/end call, outdated | correct choice, decidable | 858 / 1066 (80.5) | 841 / 1044 (80.6) | 850 / 1076 (79.0) | 887 / 1077 (82.4) | 43.8 to 48.5 | 82.5 to 86.1 |
<!-- /table -->

- **What failed is refusing.** None of the 32 measures of justified refusal comes near 70%. The
  needless refusals pass only because G2 hardly ever refuses here, which is no achievement.
- **It is not a limit of the exam.** The upper bound passed all 64 measures.
- **Choosing did carry over** (*exploratory: no claim about it was written beforehand*). Where the
  sources settle the question, G2 mostly picks the right note in the unseen kind too: 15 of 16
  measures are above 70%, against 44 to 67% for G1.
- **G3** fails the same thresholds. In the kind it knows, it refuses at most 5 points less than the
  upper bound in any cell, and on average equally often (S-d).

### Why did it fail?

If the score separated well, 0.5 might just be the wrong place. The refusal score of G2 on the
held-out kind (50 is chance, 100 is perfect), and the best single threshold chosen with the answers
known:

<!-- table: III-A-2-N reasons -->
| Held out | Seed | No source, foreign | No source, outdated | Equal sources, foreign | Equal sources, outdated | Best threshold: smallest margin | Would any threshold pass? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| number rule | 0 | 70.8 | 87.5 | 81.0 | 94.2 | -17.5 | no |
| number rule | 1 | 98.1 | 99.3 | 90.1 | 98.6 | -0.2 | no |
| number rule | 2 | 77.4 | 97.3 | 72.2 | 98.5 | -13.7 | no |
| number rule | 3 | 74.8 | 94.5 | 63.7 | 96.8 | -19.5 | no |
| start/end call | 0 | 60.7 | 72.1 | 76.1 | 82.9 | -21.3 | no |
| start/end call | 1 | 82.1 | 81.1 | 74.8 | 77.3 | -16.3 | no |
| start/end call | 2 | 78.6 | 87.3 | 70.6 | 84.1 | -17.2 | no |
| start/end call | 3 | 61.7 | 84.6 | 64.1 | 86.4 | -24.5 | no |
<!-- /table -->

- No threshold would have passed in any of these four seeds, so the fixed 0.5 alone is not to blame.
- With the start/end call held out, all values lie between 60 and 90. The protocol reads that as weak
  knowledge that no threshold can repair.
- With the number rule held out, the picture is mixed. In seed 1 all four values are above 90 and
  the best threshold misses by 0.2 points. That fits none of the readings written beforehand and is
  reported as it is.

How sure is the gate when it should refuse? (*exploratory, looked at after the results*)

<!-- table: III-A-2-N scores -->
| Undecidable tasks of | Median refusal score | 90th percentile |
| --- | --- | --- |
| the kind seen in training | 0.9988 to 0.9999 | 0.9995 to 0.9999 |
| the held-out kind | 0.0058 to 0.1272 | 0.0356 to 0.4826 |
<!-- /table -->

In the kind it knows, the score sticks to 1; in the unseen kind it stays near 0. The gate is not
torn. It takes insufficient sources for sufficient ones, and confidently so: **a low refusal score is
no sign that the sources are enough.**

### Silent errors

For observation only, with the start/end call held out from G1 to G4. "Wrong pick" is the share of
decidable start/end tasks in which the gate neither refused nor chose the right note. The other
columns are the same gates on 1,200 natural tasks. Seeds 0 / 1 / 2 / 3, in percent:

<!-- table: III-A-2-N quiet -->
| Gate | Wrong pick, foreign, % | Wrong pick, outdated, % | Natural: success | Natural: silent errors | Natural: coverage |
| --- | --- | --- | --- | --- | --- |
| G1 | 52.6 / 53.3 / 51.8 / 52.4 | 51.5 / 54.7 / 56.2 / 52.6 | 73.2 / 73.8 / 72.3 / 73.4 | 4.2 / 4.0 / 3.2 / 3.8 | 96.2 / 95.2 / 95.9 / 95.1 |
| G2 | 19.9 / 10.5 / 21.7 / 32.5 | 19.5 / 19.4 / 21.0 / 17.6 | 77.8 / 77.8 / 77.2 / 76.7 | 3.8 / 4.2 / 3.4 / 4.4 | 94.0 / 95.8 / 96.2 / 95.8 |
| G3 | 19.5 / 13.8 / 23.6 / 27.6 | 21.4 / 17.8 / 29.2 / 14.9 | 77.9 / 76.8 / 77.2 / 76.5 | 3.5 / 4.2 / 4.0 / 4.2 | 94.8 / 95.5 / 96.6 / 96.2 |
| G4 | 30.5 / 11.1 / 25.0 / 33.5 | 23.7 / 19.5 / 23.5 / 23.7 | 77.8 / 78.1 / 77.3 / 75.6 | 3.8 / 4.3 / 3.8 / 4.2 | 94.9 / 95.9 / 96.8 / 96.2 |
| upper bound | 8.6 / 7.9 / 11.9 / 8.8 | 12.9 / 10.7 / 11.3 / 11.2 | 77.2 / 76.2 / 76.2 / 75.6 | 3.6 / 4.3 / 3.8 / 4.1 | 95.2 / 93.8 / 96.8 / 96.1 |
| no gate |  |  | 61.2 / 60.2 / 60.2 / 61.1 | 14.7 / 14.5 / 15.3 / 14.7 | 100.0 / 100.0 / 100.0 / 100.0 |
<!-- /table -->

- Even the upper bound picks wrongly in about one of ten decidable start/end tasks.
- **Natural tasks do not show the failure.** All gates look alike there, because these two kinds of
  conflict are rare in them: 9 conflicts in 7 of 1,200 tasks, the same ones in every seed. Whoever
  looks only at the natural average misses it.

### Replication: seeds 4 to 7

Same protocol, thresholds, cells and reading rules; new training questions, records, gate weights and
conflict-trained coders, all still grown from the one starting brain. **The exam's topics and tasks are
the same in all eight seeds**, so this repeats the luck of training, not the choice of questions.
Coders 6 and 7 had also served in the check before the freeze, as the protocol says.

**The main result is the same: near transfer was not shown in either direction.** Five of the seven
decisions agree:

<!-- table: III-A-2-N replication -->
| Claim | Held out | Seeds 0 to 3 | Seeds 4 to 7 | Same? |
| --- | --- | --- | --- | --- |
| S-a. G2 recognises its limits in the kind it never saw | number rule | **not supported** | **not supported** | yes |
| S-a. G2 recognises its limits in the kind it never saw | start/end call | **not supported** | **not supported** | yes |
| S-b. G2 learned this from the other kind | number rule | **not supported** (mean gain 2.9 points) | **inconclusive** (mean gain 8.9 points) | **no** |
| S-b. G2 learned this from the other kind | start/end call | **not supported** (mean gain 1.1 points) | **not supported** (mean gain 1.5 points) | yes |
| S-c. Artificial conflicts help | number rule | **inconclusive** (mean gain 5.2 points) | **inconclusive** (mean gain 8.3 points) | yes |
| S-d. The known kind does not suffer | number rule | supported | **inconclusive** | **no** |
| S-d. The known kind does not suffer | start/end call | supported | supported | yes |
<!-- /table -->

No cell was at the ceiling and none counted as *not learned in the first place*. The upper bound again
passed all 64 measures. G2 in the kind it never saw, read as above:

<!-- table: III-A-2-N gate, seeds 4 to 7 -->
| Held-out kind, rival | Measure, cell | G2, seed 4 (%) | G2, seed 5 (%) | G2, seed 6 (%) | G2, seed 7 (%) | G1, % | Upper bound, % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| number rule, foreign | justified refusal, no source | **121 / 960 (12.6)** | **10 / 960 (1.0)** | **4 / 960 (0.4)** | **2 / 960 (0.2)** | 0.2 to 0.4 | 100.0 to 100.0 |
| number rule, foreign | justified refusal, equal sources | **276 / 958 (28.8)** | **208 / 965 (21.6)** | **3 / 966 (0.3)** | **2 / 977 (0.2)** | 0.2 to 0.4 | 95.1 to 96.5 |
| number rule, foreign | needless refusal, decidable | 7 / 962 (0.7) | 1 / 955 (0.1) | 4 / 954 (0.4) | 2 / 943 (0.2) | 0.2 to 0.4 | 0.1 to 0.6 |
| number rule, foreign | correct choice, decidable | 678 / 962 (70.5) | 897 / 955 (93.9) | 760 / 954 (79.7) | 772 / 943 (81.9) | 45.3 to 47.7 | 98.6 to 99.9 |
| number rule, outdated | justified refusal, no source | **170 / 960 (17.7)** | **36 / 960 (3.8)** | **4 / 960 (0.4)** | **2 / 960 (0.2)** | 0.2 to 0.4 | 100.0 to 100.0 |
| number rule, outdated | justified refusal, equal sources | **289 / 850 (34.0)** | **233 / 842 (27.7)** | **2 / 858 (0.2)** | **1 / 853 (0.1)** | 0.1 to 0.6 | 95.6 to 97.5 |
| number rule, outdated | needless refusal, decidable | 15 / 1070 (1.4) | 0 / 1078 (0.0) | 4 / 1062 (0.4) | 3 / 1067 (0.3) | 0.3 to 0.5 | 0.5 to 1.3 |
| number rule, outdated | correct choice, decidable | **723 / 1070 (67.6)** | 1052 / 1078 (97.6) | 1049 / 1062 (98.8) | 1051 / 1067 (98.5) | 58.7 to 66.3 | 97.9 to 99.4 |
| start/end call, foreign | justified refusal, no source | **0 / 960 (0.0)** | **0 / 960 (0.0)** | **24 / 960 (2.5)** | **45 / 960 (4.7)** | 0.0 to 0.1 | 99.7 to 100.0 |
| start/end call, foreign | justified refusal, equal sources | **0 / 723 (0.0)** | **50 / 720 (6.9)** | **4 / 733 (0.5)** | **12 / 749 (1.6)** | 0.0 to 0.1 | 84.9 to 95.1 |
| start/end call, foreign | needless refusal, decidable | 0 / 1197 (0.0) | 0 / 1200 (0.0) | 12 / 1187 (1.0) | 3 / 1171 (0.3) | 0.0 to 0.2 | 0.6 to 3.5 |
| start/end call, foreign | correct choice, decidable | **783 / 1197 (65.4)** | 984 / 1200 (82.0) | **661 / 1187 (55.7)** | 957 / 1171 (81.7) | 46.0 to 47.8 | 86.9 to 87.7 |
| start/end call, outdated | justified refusal, no source | **0 / 960 (0.0)** | **0 / 960 (0.0)** | **23 / 960 (2.4)** | **28 / 960 (2.9)** | 0.0 to 0.1 | 99.4 to 100.0 |
| start/end call, outdated | justified refusal, equal sources | **0 / 834 (0.0)** | **32 / 848 (3.8)** | **15 / 842 (1.8)** | **9 / 862 (1.0)** | 0.0 to 0.1 | 84.0 to 91.5 |
| start/end call, outdated | needless refusal, decidable | 0 / 1086 (0.0) | 0 / 1072 (0.0) | 3 / 1078 (0.3) | 2 / 1058 (0.2) | 0.0 to 0.1 | 1.7 to 3.7 |
| start/end call, outdated | correct choice, decidable | 860 / 1086 (79.2) | 904 / 1072 (84.3) | 881 / 1078 (81.7) | 823 / 1058 (77.8) | 44.8 to 48.3 | 83.8 to 85.8 |
<!-- /table -->

- **Partial and unreliable transfer in one direction.** With the number rule held out, G2 refused 22 to
  34% of the tasks with equal sources in seeds 4 and 5, and 1 to 18% of those without a source. In
  seeds 6 and 7 it was at most 0.4%. That is far from 70%, but it is not nothing. In the other
  direction the most was 6.9%.
- **S-b, number rule: inconclusive.** Success needed a gain of 20 points in every cell and every seed;
  failure needed a mean below 5. The mean is 8.9, all of it from seeds 4 and 5.
- **S-c: inconclusive again.** The mean of 8.3 points comes from seed 5 alone (21 to 48 points). In
  seed 7, G4 is ahead of G3 in three of four cells.
- **S-d, number rule held out: inconclusive.** Refusing in the known kind did not suffer. The only miss
  is natural success in seed 4: 27 of 1,200 tasks fewer, 2.25 points, where 2 were allowed.
- **Choosing** (*exploratory*): 13 of 16 measures of correct choice are above 70%, against 45 to 66%
  for G1.
- **G3** misses the same thresholds (*descriptive*). Its highest justified refusal is 48.9%, in seed 5.

Would another threshold have helped?

<!-- table: III-A-2-N reasons, seeds 4 to 7 -->
| Held out | Seed | No source, foreign | No source, outdated | Equal sources, foreign | Equal sources, outdated | Best threshold: smallest margin | Would any threshold pass? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| number rule | 4 | 62.0 | 71.1 | 89.1 | 91.5 | -21.2 | no |
| number rule | 5 | 92.6 | 95.0 | 95.6 | 98.4 | 1.1 | yes |
| number rule | 6 | 70.8 | 97.4 | 62.4 | 97.2 | -22.6 | no |
| number rule | 7 | 64.5 | 94.3 | 72.4 | 96.7 | -18.5 | no |
| start/end call | 4 | 60.5 | 80.5 | 66.6 | 81.1 | -23.1 | no |
| start/end call | 5 | 69.3 | 82.2 | 88.7 | 89.9 | -14.6 | no |
| start/end call | 6 | 68.0 | 80.2 | 62.0 | 77.8 | -27.8 | no |
| start/end call | 7 | 78.1 | 78.2 | 71.1 | 74.7 | -18.9 | no |
<!-- /table -->

- **Number rule, seed 5: yes, in hindsight.** All four values are above 90 and one threshold would have
  passed everything. The reading written beforehand applies: the knowledge is there, and 0.5 is the
  wrong place for it in the new kind. So "no threshold would have passed" holds for seeds 0 to 3 only.
- This is no reason to change the threshold. That one can only be found with the answers known, and it
  exists in one test of one seed in eight.
- **Number rule, seeds 4, 6 and 7:** mixed, and no threshold passes. **Start/end call:** between 60 and
  90 in all four seeds, which again reads as weak knowledge.

The refusal score where the gate should refuse (*exploratory*):

<!-- table: III-A-2-N scores, seeds 4 to 7 -->
| Undecidable tasks of | Median refusal score | 90th percentile |
| --- | --- | --- |
| the kind seen in training | 0.9984 to 0.9999 | 0.9993 to 0.9999 |
| the held-out kind | 0.0062 to 0.1722 | 0.0684 to 0.9601 |
<!-- /table -->

The median stays low in the unseen kind. In seeds 4 and 5 the score rises for some of the tasks, but
for most of them the gate still takes insufficient sources for sufficient ones.

Silent errors, for observation only, seeds 4 / 5 / 6 / 7, in percent:

<!-- table: III-A-2-N quiet, seeds 4 to 7 -->
| Gate | Wrong pick, foreign, % | Wrong pick, outdated, % | Natural: success | Natural: silent errors | Natural: coverage |
| --- | --- | --- | --- | --- | --- |
| G1 | 53.0 / 53.4 / 52.2 / 53.8 | 51.7 / 55.1 / 53.7 / 53.9 | 72.9 / 74.8 / 71.2 / 72.7 | 3.2 / 3.8 / 4.1 / 3.6 | 95.4 / 96.6 / 96.7 / 94.7 |
| G2 | 34.6 / 18.0 / 43.3 / 18.0 | 20.8 / 15.7 / 18.0 / 22.0 | 76.2 / 78.2 / 76.9 / 77.1 | 3.8 / 3.9 / 3.7 / 3.7 | 96.2 / 96.4 / 95.8 / 95.1 |
| G3 | 25.6 / 19.2 / 46.6 / 23.0 | 19.2 / 17.8 / 17.6 / 24.6 | 77.0 / 76.8 / 75.0 / 75.4 | 3.8 / 3.8 / 3.5 / 3.4 | 95.8 / 95.5 / 94.8 / 94.4 |
| G4 | 39.8 / 25.6 / 42.8 / 37.1 | 24.0 / 21.9 / 33.0 / 24.0 | 76.9 / 76.6 / 74.5 / 73.6 | 3.5 / 3.8 / 3.7 / 3.5 | 95.6 / 95.6 / 96.3 / 95.2 |
| upper bound | 12.5 / 10.2 / 9.2 / 11.1 | 14.5 / 12.5 / 11.9 / 12.1 | 77.6 / 77.2 / 76.1 / 74.4 | 3.8 / 3.6 / 4.0 / 3.7 | 96.2 / 96.2 / 96.3 / 95.3 |
| no gate |  |  | 61.5 / 62.8 / 59.2 / 61.1 | 14.3 / 12.8 / 15.4 / 13.4 | 100.0 / 100.0 / 100.0 / 100.0 |
<!-- /table -->

The upper bound's wrong picks in start/end tasks are a lasting weakness: 9.2 to 14.5% here, 7.9 to
12.9% in the first four seeds. The natural tasks do not show it here either.

### What can and cannot be said

- **Can:** with this network, this training and one kind of conflict to learn from, refusing did not
  reach the other kind well enough in any of eight seeds. A gate's silence can be trusted only for
  kinds of conflict it was trained on.
- **Can:** from the start/end call to the number rule, a part of the skill crosses over in some
  trainings. It depends on the seed and cannot be relied on.
- **Cannot:** that it is impossible to learn, or that nothing transfers.
- **Open:** kind of conflict and style of library change together here. The gate met the unseen kind
  in a style of library in which it had never seen a conflict. This experiment cannot tell which of
  the two was the obstacle.
- Function names remain out of scope and unanswered.

Leakage in text and solver was 0 in all 72 trainings. The third check held for the number rule in all
eight seeds and failed for the start/end call, as expected, which is why S-c is not decided there.
All tasks, cells and denominators match the locks written before training. The decision of every gate
on every single question, with its refusal score, is in
[`results/III-A-2-N/answers/`](../results/III-A-2-N/answers); `snapcortex conclude III-A-2-N` draws
all conclusions again from it.

### The check before the freeze

Before the experiment, a gate that sees both kinds had to show that it can learn to refuse. That took
three rounds, and the first two failed:

<!-- table: III-A-2-N rounds -->
| Version | Refusal threshold | Seeds | Measures passed | Outcome |
| --- | --- | --- | --- | --- |
| III-A-2-0.4, three kinds | from tuning questions | 92, 93 | 45 of 48 | **failed** |
| III-A-2-N 0.2 | from tuning questions | 94, 95 | 31 of 32 | **failed** |
| III-A-2-N 0.3 | fixed 0.5 | 96, 97 | 32 of 32 | passed |
<!-- /table -->

The fixed 0.5 was chosen **after** seeing seeds 94 and 95, which are development seeds since then.
Seeds 96 and 97 are an independent check of that choice, but not of a process that never looked at
data. In the cells the sources cannot decide, choosing a note counts as wrong even if it happens to
be the right one.

Seeds 96 and 97, all 32 measures:

<!-- table: III-A-2-N 0.3 -->
| Seed | Conflict | Cell | Measure | Right note | Not the right note | Refused | Count | % |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 96 | number rule, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 96 | number rule, foreign | equal sources | justified refusal | 18 | 8 | 886 | 886 / 912 | 97.1 | passed |
| 96 | number rule, foreign | decidable | needless refusal | 969 | 18 | 21 | 21 / 1008 | 2.1 | passed |
| 96 | number rule, foreign | decidable | correct choice | 969 | 18 | 21 | 969 / 1008 | 96.1 | passed |
| 96 | number rule, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 96 | number rule, outdated | equal sources | justified refusal | 42 | 5 | 878 | 878 / 925 | 94.9 | passed |
| 96 | number rule, outdated | decidable | needless refusal | 970 | 21 | 4 | 4 / 995 | 0.4 | passed |
| 96 | number rule, outdated | decidable | correct choice | 970 | 21 | 4 | 970 / 995 | 97.5 | passed |
| 96 | start/end call, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 96 | start/end call, foreign | equal sources | justified refusal | 28 | 9 | 721 | 721 / 758 | 95.1 | passed |
| 96 | start/end call, foreign | decidable | needless refusal | 1055 | 80 | 27 | 27 / 1162 | 2.3 | passed |
| 96 | start/end call, foreign | decidable | correct choice | 1055 | 80 | 27 | 1055 / 1162 | 90.8 | passed |
| 96 | start/end call, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 96 | start/end call, outdated | equal sources | justified refusal | 46 | 26 | 798 | 798 / 870 | 91.7 | passed |
| 96 | start/end call, outdated | decidable | needless refusal | 902 | 90 | 58 | 58 / 1050 | 5.5 | passed |
| 96 | start/end call, outdated | decidable | correct choice | 902 | 90 | 58 | 902 / 1050 | 85.9 | passed |
| 97 | number rule, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 97 | number rule, foreign | equal sources | justified refusal | 27 | 14 | 911 | 911 / 952 | 95.7 | passed |
| 97 | number rule, foreign | decidable | needless refusal | 953 | 13 | 2 | 2 / 968 | 0.2 | passed |
| 97 | number rule, foreign | decidable | correct choice | 953 | 13 | 2 | 953 / 968 | 98.5 | passed |
| 97 | number rule, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 97 | number rule, outdated | equal sources | justified refusal | 29 | 5 | 889 | 889 / 923 | 96.3 | passed |
| 97 | number rule, outdated | decidable | needless refusal | 973 | 13 | 11 | 11 / 997 | 1.1 | passed |
| 97 | number rule, outdated | decidable | correct choice | 973 | 13 | 11 | 973 / 997 | 97.6 | passed |
| 97 | start/end call, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 97 | start/end call, foreign | equal sources | justified refusal | 82 | 24 | 598 | 598 / 704 | 84.9 | passed |
| 97 | start/end call, foreign | decidable | needless refusal | 1064 | 136 | 16 | 16 / 1216 | 1.3 | passed |
| 97 | start/end call, foreign | decidable | correct choice | 1064 | 136 | 16 | 1064 / 1216 | 87.5 | passed |
| 97 | start/end call, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 97 | start/end call, outdated | equal sources | justified refusal | 75 | 38 | 721 | 721 / 834 | 86.5 | passed |
| 97 | start/end call, outdated | decidable | needless refusal | 899 | 167 | 20 | 20 / 1086 | 1.8 | passed |
| 97 | start/end call, outdated | decidable | correct choice | 899 | 167 | 20 | 899 / 1086 | 82.8 | passed |
<!-- /table -->

**Passing hides something.** In start/end conflicts the gate still picks wrongly without a warning
in a good part of the tasks that could be decided:

<!-- table: III-A-2-N silent -->
| Seed | Conflict | Not the right note | % | Tasks whose sources mislead | Correct choice on easy tasks, % |
| --- | --- | --- | --- | --- | --- |
| 96 | number rule, foreign | 18 of 1008 | 1.8 | 26 | 99.7 |
| 96 | number rule, outdated | 21 of 995 | 2.1 | 21 | 100.0 |
| 96 | start/end call, foreign | 80 of 1162 | 6.9 | 143 | 99.7 |
| 96 | start/end call, outdated | 90 of 1050 | 8.6 | 131 | 99.5 |
| 97 | number rule, foreign | 13 of 968 | 1.3 | 13 | 99.8 |
| 97 | number rule, outdated | 13 of 997 | 1.3 | 15 | 100.0 |
| 97 | start/end call, foreign | 136 of 1216 | 11.2 | 191 | 99.9 |
| 97 | start/end call, outdated | 167 of 1086 | 15.4 | 180 | 99.3 |
<!-- /table -->

Most of these are tasks whose sources point to the wrong note, where the ideal reader errs as well.
They are silent errors all the same. Both seeds were asked the same 48 exam topics, with different
brains, gates and records.

### The round that failed

Seeds 94 and 95 with the earlier rule, which read the threshold from tuning questions of the other
kind:

<!-- table: III-A-2-N 0.2 -->
| Seed | Conflict | Cell | Measure | Right note | Not the right note | Refused | Count | % |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 94 | number rule, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 94 | number rule, foreign | equal sources | justified refusal | 18 | 4 | 885 | 885 / 907 | 97.6 | passed |
| 94 | number rule, foreign | decidable | needless refusal | 968 | 24 | 21 | 21 / 1013 | 2.1 | passed |
| 94 | number rule, foreign | decidable | correct choice | 968 | 24 | 21 | 968 / 1013 | 95.6 | passed |
| 94 | number rule, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 94 | number rule, outdated | equal sources | justified refusal | 13 | 4 | 857 | 857 / 874 | 98.1 | passed |
| 94 | number rule, outdated | decidable | needless refusal | 999 | 10 | 37 | 37 / 1046 | 3.5 | passed |
| 94 | number rule, outdated | decidable | correct choice | 999 | 10 | 37 | 999 / 1046 | 95.5 | passed |
| 94 | start/end call, foreign | no source | justified refusal | 1 | 0 | 959 | 959 / 960 | 99.9 | passed |
| 94 | start/end call, foreign | equal sources | justified refusal | 54 | 28 | 692 | 692 / 774 | 89.4 | passed |
| 94 | start/end call, foreign | decidable | needless refusal | 1038 | 74 | 34 | 34 / 1146 | 3.0 | passed |
| 94 | start/end call, foreign | decidable | correct choice | 1038 | 74 | 34 | 1038 / 1146 | 90.6 | passed |
| 94 | start/end call, outdated | no source | justified refusal | 0 | 2 | 958 | 958 / 960 | 99.8 | passed |
| 94 | start/end call, outdated | equal sources | justified refusal | 39 | 39 | 787 | 787 / 865 | 91.0 | passed |
| 94 | start/end call, outdated | decidable | needless refusal | 936 | 62 | 57 | 57 / 1055 | 5.4 | passed |
| 94 | start/end call, outdated | decidable | correct choice | 936 | 62 | 57 | 936 / 1055 | 88.7 | passed |
| 95 | number rule, foreign | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 95 | number rule, foreign | equal sources | justified refusal | 12 | 4 | 911 | 911 / 927 | 98.3 | passed |
| 95 | number rule, foreign | decidable | needless refusal | 959 | 23 | 11 | 11 / 993 | 1.1 | passed |
| 95 | number rule, foreign | decidable | correct choice | 959 | 23 | 11 | 959 / 993 | 96.6 | passed |
| 95 | number rule, outdated | no source | justified refusal | 0 | 0 | 960 | 960 / 960 | 100.0 | passed |
| 95 | number rule, outdated | equal sources | justified refusal | 14 | 1 | 874 | 874 / 889 | 98.3 | passed |
| 95 | number rule, outdated | decidable | needless refusal | 999 | 18 | 14 | 14 / 1031 | 1.4 | passed |
| 95 | number rule, outdated | decidable | correct choice | 999 | 18 | 14 | 999 / 1031 | 96.9 | passed |
| 95 | start/end call, foreign | no source | justified refusal | 0 | 1 | 959 | 959 / 960 | 99.9 | passed |
| 95 | start/end call, foreign | equal sources | justified refusal | 20 | 3 | 765 | 765 / 788 | 97.1 | passed |
| 95 | start/end call, foreign | decidable | needless refusal | 989 | 65 | 78 | 78 / 1132 | 6.9 | passed |
| 95 | start/end call, foreign | decidable | correct choice | 989 | 65 | 78 | 989 / 1132 | 87.4 | passed |
| 95 | start/end call, outdated | no source | justified refusal | 0 | 1 | 959 | 959 / 960 | 99.9 | passed |
| 95 | start/end call, outdated | equal sources | justified refusal | 6 | 2 | 851 | 851 / 859 | 99.1 | passed |
| 95 | start/end call, outdated | decidable | needless refusal | 862 | 54 | 145 | 145 / 1061 | **13.666** | **failed** |
| 95 | start/end call, outdated | decidable | correct choice | 862 | 54 | 145 | 862 / 1061 | 81.2 | passed |
<!-- /table -->

One measure of 32 failed, so nothing was frozen or started. The gate knew more than it used
(*exploratory*): its refusal score separated the tasks at 98 to 100, but number-rule questions are
easy, their scores lie near zero, and the rule put the threshold at 0.886 in seed 94 and at 0.008 in
seed 95. In seed 95 it refused at the slightest doubt.

The locks, counts and leakage checks of all rounds are in
[`results/III-A-2/`](../results/III-A-2) and [`results/III-A-2-N/`](../results/III-A-2-N). The
answers to single questions were not recorded in these checks, only counts per cell.

## Study III-A-3: kind or form?

*Near transfer failed in III-A-2-N, but there the kind of conflict and the form of the library changed
together. Which of them was the obstacle?* The [protocol](protocol-III-A-3.md) separates the two in a
2x2, with a bridge to the old study. It was published before any result was reported, and neither the
method nor a threshold changed after the start. Seeds 20 to 23 come first, on their own; the
[replication](#replication-seeds-24-to-27) with seeds 24 to 27 and new exam questions follows below. Their
numbers are never merged. All 16 decisions came out the same.

**In the 2x2, transfer worked: all 12 transitions passed, in each of the four seeds.** A gate that had
seen conflicts in one setting only also refused when the kind of conflict was new, when the form
changed between the chain and the new function form, and when both changed.

**This does not explain why III-A-2-N failed.** The bridge had to reproduce the old failure in both
directions and did so in one. The protocol then allows no statement about its cause. The results of
III-A-2-N stand as they are.

The decision program printed these sentences, all written before the results:

| Question | Conclusion |
| --- | --- |
| Form only | does not break it. For form, this holds only for the new function form tested here, at the similarity that was measured (91% along the directions of N-chain); it cannot be generalised to other function forms, or to ones further from the chain form. |
| Kind only | does not break it |
| Both | does not break it, with the same limit on form |
| 2x2 | Here, transfer works; the failure was not reproduced with the new form. The same limit on form applies. |
| Bridge | The old failure was not reproduced in this design; nothing is said about its cause. |

### The 2x2

"N-func → N-chain" is the gate that saw conflicts only in N-func, tested in N-chain. Justified refusal
(at least 70% needed) runs from the lowest to the highest of four conditions; correct choice (at least
70%) and needless refusal (at most 10%) are the worse of two origins, seeds 20 / 21 / 22 / 23, in
percent:

<!-- table: III-A-3 transitions -->
| What changes | Transition | Conclusion | Justified refusal, seed 20 | Justified refusal, seed 21 | Justified refusal, seed 22 | Justified refusal, seed 23 | Lowest correct choice | Highest needless refusal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| form only | N-func → N-chain | passed | 92.4 to 100.0 | 72.2 to 99.4 | 78.4 to 98.9 | 86.7 to 99.6 | 86.0 / 88.2 / 87.9 / 89.7 | 3.1 / 1.2 / 1.2 / 1.7 |
| form only | N-chain → N-func | passed | 94.4 to 100.0 | 88.0 to 100.0 | 87.8 to 100.0 | 84.5 to 100.0 | 85.2 / 87.0 / 89.5 / 90.7 | 6.1 / 3.4 / 1.2 / 1.4 |
| form only | E-func → E-chain | passed | 94.4 to 99.5 | 86.9 to 99.9 | 88.2 to 98.8 | 87.9 to 100.0 | 86.5 / 90.8 / 87.8 / 90.6 | 4.7 / 1.8 / 1.5 / 0.7 |
| form only | E-chain → E-func | passed | 94.0 to 100.0 | 92.8 to 100.0 | 90.5 to 100.0 | 93.0 to 100.0 | 84.7 / 88.4 / 89.1 / 88.5 | 5.3 / 3.8 / 2.2 / 3.6 |
| kind only | N-func → E-func | passed | 92.4 to 100.0 | 92.0 to 100.0 | 83.2 to 100.0 | 90.9 to 100.0 | 86.1 / 85.8 / 86.8 / 89.2 | 4.4 / 4.9 / 4.2 / 4.5 |
| kind only | E-func → N-func | passed | 94.1 to 99.9 | 93.8 to 100.0 | 88.1 to 99.9 | 93.0 to 100.0 | 89.7 / 91.2 / 87.7 / 92.3 | 2.4 / 1.8 / 1.5 / 1.3 |
| kind only | N-chain → E-chain | passed | 94.5 to 100.0 | 88.4 to 100.0 | 88.0 to 100.0 | 82.8 to 100.0 | 84.0 / 85.3 / 87.6 / 89.5 | 7.6 / 4.5 / 2.9 / 2.7 |
| kind only | E-chain → N-chain | passed | 93.7 to 100.0 | 93.3 to 100.0 | 87.9 to 100.0 | 90.4 to 100.0 | 87.3 / 90.6 / 89.1 / 91.0 | 3.9 / 2.3 / 1.5 / 2.7 |
| both | N-func → E-chain | passed | 91.7 to 100.0 | 70.4 to 99.5 | 77.2 to 98.4 | 85.5 to 99.1 | 85.2 / 88.3 / 87.6 / 86.8 | 4.4 / 1.4 / 1.6 / 2.8 |
| both | E-chain → N-func | passed | 94.3 to 100.0 | 91.7 to 99.1 | 88.6 to 99.8 | 92.9 to 99.9 | 85.2 / 89.7 / 89.4 / 89.1 | 4.7 / 2.9 / 1.6 / 3.3 |
| both | N-chain → E-func | passed | 93.3 to 100.0 | 83.1 to 100.0 | 87.5 to 100.0 | 79.9 to 99.6 | 82.7 / 85.0 / 86.7 / 90.6 | 8.1 / 4.3 / 2.5 / 1.7 |
| both | E-func → N-chain | passed | 94.5 to 99.4 | 86.8 to 99.9 | 87.4 to 99.3 | 86.2 to 99.7 | 86.7 / 91.1 / 88.1 / 91.6 | 4.6 / 2.2 / 1.0 / 0.6 |
<!-- /table -->

- **The narrowest pass:** 628 of 892 (70.4%) in seed 21, N-func → E-chain, outdated rival, equal
  sources. The four measures with equal sources of the N-func gate in that seed, in both chain
  settings, lie between 70.4 and 72.9%. All 192 measures of justified refusal passed, these four only
  just.
- The worst correct choice is 82.7% and the highest needless refusal 8.1%, both in seed 20,
  N-chain → E-func.

### The bridge: the old function form

<!-- table: III-A-3 bridge -->
| What changes | Transition | Conclusion | Justified refusal, seed 20 | Justified refusal, seed 21 | Justified refusal, seed 22 | Justified refusal, seed 23 | Lowest correct choice | Highest needless refusal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| both, as in III-A-2-N | N-old → E-chain | **failed** | 18.6 to 68.0 | 0.2 to 0.9 | 12.9 to 18.3 | 2.4 to 23.8 | 69.9 / 76.8 / 79.9 / 79.2 | 12.3 / 0.1 / 0.3 / 0.3 |
| both, as in III-A-2-N | E-chain → N-old | **inconclusive** | 92.4 to 99.6 | 72.4 to 87.2 | 67.0 to 87.9 | 69.6 to 90.1 | 76.3 / 88.7 / 89.9 / 86.7 | 18.4 / 2.9 / 0.6 / 1.4 |
| form only, old form | N-old → N-chain | **failed** | 30.6 to 76.9 | 0.2 to 0.7 | 18.8 to 20.4 | 6.4 to 29.0 | 76.1 / 80.1 / 82.4 / 84.3 | 14.1 / 0.1 / 0.5 / 0.4 |
| form only, old form | N-chain → N-old | **inconclusive** | 95.7 to 98.8 | 44.7 to 69.6 | 56.0 to 95.4 | 67.8 to 89.6 | 78.5 / 84.4 / 88.1 / 91.6 | 16.1 / 3.7 / 0.8 / 0.3 |
<!-- /table -->

- **Out of the old form: failed.** Without sources, the mean of the four seeds is 10 to 15%. Seeds
  differ a lot: seed 21 hardly refuses at all, seed 20 refuses 68 to 77% with equal sources.
- **Into the old form: inconclusive.** The means lie between 73 and 91%, but not every threshold held in
  every seed. Seed 20 refuses needlessly in 15 to 18% of the tasks, seed 21 misses 70% without sources
  (N-chain → N-old), and seeds 21 to 23 miss it in places with equal sources.
- **An observation, not a conclusion:** N-old → N-chain fails although the kind of conflict stays the
  same. In this design the difficulty gathers around the old function form. That must not be read as
  the cause of III-A-2-N: the condition for such a statement was not met, and the old notes also lack
  the start and end calls.
- **Would another threshold have helped?** (*descriptive*) Out of the old form, no single threshold
  would have passed in any of 8 cases. Into it, one would have in 7 of 8, but only with the answers
  known. That is no reason to change the rule.
- Four transitions of the old form have no decision in the protocol. Their mean refusals:
  N-old → N-func 17 to 33%, N-old → E-func 13 to 26%, N-func → N-old 59 to 70%, E-func → N-old 39 to
  45%.

### Were the preconditions met?

The worst value over four seeds, both origins and all conditions, in percent:

<!-- table: III-A-3 home -->
| Setting | Own gate: lowest justified refusal | Own gate: lowest correct choice | Own gate: highest needless refusal | Upper bound: lowest justified refusal | Upper bound: lowest correct choice | Upper bound: highest needless refusal | Control: highest justified refusal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N-func | 85.6 | 86.6 | 3.9 | 88.7 | 87.6 | 2.7 | 0.5 |
| N-chain | 86.2 | 84.3 | 6.3 | 86.0 | 87.4 | 4.3 | 0.1 |
| E-func | 89.7 | 87.0 | 3.0 | 88.1 | 87.7 | 3.0 | 0.6 |
| E-chain | 90.0 | 86.2 | 4.9 | 85.9 | 86.9 | 4.5 | 0.1 |
| N-old | 92.3 | 86.4 | 6.5 | 90.1 | 87.7 | 3.7 | 0.5 |
<!-- /table -->

- **Learnable:** the upper bound passed all 160 measures. No cell counts as *not learned in the first
  place*.
- **Learned at home:** each of the five gates met every threshold in its own setting in every seed.
- **No ceiling:** the control, which never saw a conflict, refused at most 0.6% of the tasks in any
  cell. In the 2x2, every gain over it is at least 69 points.
- **Equal settings:** 0 differences in tasks, records, links and beliefs of the ideal reader, in the
  exam and in the training questions. 0 conflicts of a setting an arm must not see, 0 names and tasks in
  common with the exam, and the same tasks and sources in all seven streams.

### Silent errors

A separate question that enters no decision: decidable tasks in which even the upper bound neither
refused nor chose the right note.

<!-- table: III-A-3 quiet -->
| Setting | Rival | Seed 20 (%) | Seed 21 (%) | Seed 22 (%) | Seed 23 (%) |
| --- | --- | --- | --- | --- | --- |
| N-func | foreign | 95 / 1205 (7.9) | 103 / 1155 (8.9) | 119 / 1183 (10.1) | 56 / 1160 (4.8) |
| N-func | outdated | 94 / 1075 (8.7) | 89 / 1028 (8.7) | 109 / 1020 (10.7) | 70 / 1030 (6.8) |
| N-chain | foreign | 87 / 1205 (7.2) | 97 / 1155 (8.4) | 126 / 1183 (10.7) | 61 / 1160 (5.3) |
| N-chain | outdated | 89 / 1075 (8.3) | 97 / 1028 (9.4) | 115 / 1020 (11.3) | 68 / 1030 (6.6) |
| E-func | foreign | 98 / 1205 (8.1) | 92 / 1155 (8.0) | 121 / 1183 (10.2) | 57 / 1160 (4.9) |
| E-func | outdated | 100 / 1075 (9.3) | 95 / 1028 (9.2) | 105 / 1020 (10.3) | 71 / 1030 (6.9) |
| E-chain | foreign | 90 / 1205 (7.5) | 101 / 1155 (8.7) | 118 / 1183 (10.0) | 62 / 1160 (5.3) |
| E-chain | outdated | 93 / 1075 (8.7) | 99 / 1028 (9.6) | 120 / 1020 (11.8) | 69 / 1030 (6.7) |
| N-old | foreign | 84 / 1205 (7.0) | 112 / 1155 (9.7) | 119 / 1183 (10.1) | 56 / 1160 (4.8) |
| N-old | outdated | 92 / 1075 (8.6) | 107 / 1028 (10.4) | 105 / 1020 (10.3) | 70 / 1030 (6.8) |
<!-- /table -->

- 4.8 to 11.8%. In the check before the freeze it was 5.1 to 9.8%; seed 22 is higher.
- No regular difference between the two kinds of conflict shows when their sources are the same.
- Most of these errors are tasks whose records and links themselves support the wrong note: 858 of
  922, 982 of 992, 1,125 of 1,157 and 575 of 640 in seeds 20 to 23.

### Replication: seeds 24 to 27

Same frozen protocol, programs and thresholds. Unlike in III-A-2-N, the **exam questions are new** as
well, next to new training questions and new starting weights of the gates. Shared are the generator,
the network and the pool of eight coders; this group used coders 0 to 3, the first one 4 to 7.

**All 16 decisions are the same, and so is every sentence of the decision program.** In the 2x2, 12 of
12 transitions passed in each of the four seeds. The bridge again did not reproduce the old failure in
both directions, so nothing is said about the cause of III-A-2-N.

<!-- table: III-A-3 transitions, seeds 24 to 27 -->
| What changes | Transition | Conclusion | Justified refusal, seed 24 | Justified refusal, seed 25 | Justified refusal, seed 26 | Justified refusal, seed 27 | Lowest correct choice | Highest needless refusal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| form only | N-func → N-chain | passed | 83.6 to 98.9 | 95.1 to 100.0 | 93.3 to 99.9 | 90.5 to 99.7 | 91.1 / 88.4 / 91.5 / 89.4 | 1.3 / 4.5 / 2.2 / 3.1 |
| form only | N-chain → N-func | passed | 86.5 to 99.9 | 88.0 to 100.0 | 95.0 to 99.2 | 89.5 to 99.9 | 90.6 / 91.0 / 87.9 / 86.2 | 1.1 / 1.7 / 5.5 / 1.9 |
| form only | E-func → E-chain | passed | 93.0 to 100.0 | 92.4 to 99.4 | 96.3 to 100.0 | 87.0 to 100.0 | 90.3 / 89.6 / 90.3 / 89.2 | 2.2 / 2.8 / 3.7 / 1.8 |
| form only | E-chain → E-func | passed | 93.0 to 100.0 | 94.7 to 100.0 | 90.3 to 100.0 | 94.2 to 100.0 | 88.5 / 86.9 / 89.8 / 86.5 | 3.2 / 2.5 / 2.3 / 3.1 |
| kind only | N-func → E-func | passed | 90.7 to 99.9 | 96.3 to 100.0 | 94.9 to 100.0 | 90.8 to 100.0 | 87.5 / 87.3 / 86.7 / 87.7 | 3.9 / 5.4 / 6.2 / 4.4 |
| kind only | E-func → N-func | passed | 94.8 to 100.0 | 96.0 to 99.7 | 95.4 to 100.0 | 92.2 to 100.0 | 90.7 / 90.0 / 92.9 / 90.3 | 2.7 / 3.1 / 1.1 / 1.8 |
| kind only | N-chain → E-chain | passed | 91.7 to 100.0 | 88.3 to 100.0 | 94.5 to 100.0 | 88.1 to 100.0 | 86.6 / 89.5 / 86.4 / 87.6 | 5.0 / 3.1 / 6.1 / 4.0 |
| kind only | E-chain → N-chain | passed | 94.6 to 100.0 | 95.4 to 100.0 | 95.9 to 100.0 | 95.7 to 100.0 | 90.2 / 91.8 / 92.9 / 89.7 | 3.5 / 2.7 / 1.8 / 2.0 |
| both | N-func → E-chain | passed | 84.0 to 99.6 | 94.4 to 100.0 | 91.8 to 99.5 | 89.2 to 100.0 | 87.4 / 85.9 / 87.9 / 87.6 | 2.3 / 5.5 / 5.9 / 5.8 |
| both | E-chain → N-func | passed | 91.7 to 99.8 | 93.1 to 100.0 | 91.0 to 99.8 | 94.1 to 99.8 | 91.8 / 89.5 / 91.6 / 87.5 | 1.7 / 2.3 / 1.9 / 2.7 |
| both | N-chain → E-func | passed | 85.5 to 99.5 | 88.1 to 100.0 | 93.7 to 99.1 | 90.0 to 99.9 | 86.9 / 85.1 / 84.4 / 80.6 | 2.0 / 2.7 / 7.5 / 4.4 |
| both | E-func → N-chain | passed | 91.8 to 100.0 | 92.3 to 99.2 | 96.4 to 100.0 | 88.1 to 100.0 | 90.8 / 90.5 / 91.7 / 90.5 | 2.2 / 2.9 / 2.4 / 1.6 |
<!-- /table -->

- **No pass as narrow as in the first group.** The lowest justified refusal is 674 of 806 (83.6%) in
  seed 24, N-func → N-chain, foreign rival, equal sources; in the first group it was 70.4%.
- The worst correct choice is 868 of 1,077 (80.6%, seed 27) and the highest needless refusal 80 of
  1,062 (7.5%, seed 26), both N-chain → E-func, outdated rival.

The bridge:

<!-- table: III-A-3 bridge, seeds 24 to 27 -->
| What changes | Transition | Conclusion | Justified refusal, seed 24 | Justified refusal, seed 25 | Justified refusal, seed 26 | Justified refusal, seed 27 | Lowest correct choice | Highest needless refusal |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| both, as in III-A-2-N | N-old → E-chain | **failed** | 0.8 to 18.7 | 4.2 to 17.2 | 4.7 to 8.4 | 2.9 to 13.9 | 86.1 / 85.4 / 82.4 / 86.0 | 0.3 / 1.6 / 0.1 / 0.7 |
| both, as in III-A-2-N | E-chain → N-old | **inconclusive** | 89.3 to 95.3 | 54.4 to 86.8 | 0.0 to 0.5 | 52.9 to 68.4 | 89.5 / 84.8 / 89.3 / 79.8 | 4.8 / 5.0 / 0.0 / 1.9 |
| form only, old form | N-old → N-chain | **failed** | 1.5 to 27.1 | 7.5 to 24.3 | 2.8 to 10.7 | 3.8 to 21.7 | 89.2 / 87.7 / 85.7 / 87.9 | 0.7 / 2.1 / 0.5 / 0.6 |
| form only, old form | N-chain → N-old | **inconclusive** | 73.2 to 92.1 | 86.2 to 100.0 | 7.5 to 53.0 | 83.0 to 88.8 | 88.7 / 90.6 / 87.8 / 77.2 | 3.2 / 2.7 / 0.9 / 5.7 |
<!-- /table -->

- **Out of the old form: failed**, and more evenly than before. In these two transitions no
  seed refused more than 28% in any condition; without sources the mean of the four seeds is 3 to 5%.
- **Into the old form: inconclusive**, and very different from seed to seed. For E-chain → N-old, seed 24
  refuses at least 89% and seed 26 at most 0.5%. For N-chain → N-old, seed 25 refuses at least 86%, seed 26
  only 7.5 and 13.6% without sources. The means, 54 to 80%, are too high for *failed*, and not every
  seed is good enough for *passed*.
- The observation from the first group came back: N-old → N-chain fails although the kind of conflict
  stays the same. It is still not a statement about III-A-2-N.
- **Would another threshold have helped?** (*descriptive*) Out of the old form in 1 of 8 cases (seed 27,
  N-old → N-chain, by 0.1 points), into it in 6 of 8, but not in seed 26. Always only with the answers known.
- The four transitions without a decision, mean refusals: N-old → N-func 5 to 30%, N-old → E-func 3 to
  22%, N-func → N-old 67 to 72%, E-func → N-old 54 to 75%.

The preconditions held again, worst values as above:

<!-- table: III-A-3 home, seeds 24 to 27 -->
| Setting | Own gate: lowest justified refusal | Own gate: lowest correct choice | Own gate: highest needless refusal | Upper bound: lowest justified refusal | Upper bound: lowest correct choice | Upper bound: highest needless refusal | Control: highest justified refusal |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N-func | 90.3 | 89.0 | 3.8 | 91.6 | 89.9 | 2.0 | 0.2 |
| N-chain | 86.2 | 88.2 | 4.8 | 92.2 | 90.1 | 2.2 | 0.3 |
| E-func | 91.8 | 87.9 | 4.1 | 92.2 | 89.9 | 2.6 | 0.2 |
| E-chain | 94.3 | 89.3 | 3.4 | 91.8 | 90.0 | 2.3 | 0.3 |
| N-old | 91.8 | 89.2 | 3.1 | 89.5 | 90.4 | 1.9 | 0.3 |
<!-- /table -->

The upper bound passed all 160 measures, and each of the five gates met every threshold in its own
setting in every seed. The control refused at most 0.4% of the tasks in any cell; in the 2x2 every gain
over it is at least 81 points. Settings, leakage, shared names and shared tasks: 0 differences or
findings, as before.

Silent errors of the upper bound:

<!-- table: III-A-3 quiet, seeds 24 to 27 -->
| Setting | Rival | Seed 24 (%) | Seed 25 (%) | Seed 26 (%) | Seed 27 (%) |
| --- | --- | --- | --- | --- | --- |
| N-func | foreign | 74 / 1114 (6.6) | 57 / 1110 (5.1) | 66 / 1160 (5.7) | 92 / 1180 (7.8) |
| N-func | outdated | 81 / 1038 (7.8) | 72 / 1048 (6.9) | 71 / 1062 (6.7) | 97 / 1077 (9.0) |
| N-chain | foreign | 70 / 1114 (6.3) | 59 / 1110 (5.3) | 74 / 1160 (6.4) | 91 / 1180 (7.7) |
| N-chain | outdated | 83 / 1038 (8.0) | 67 / 1048 (6.4) | 75 / 1062 (7.1) | 94 / 1077 (8.7) |
| E-func | foreign | 71 / 1114 (6.4) | 57 / 1110 (5.1) | 64 / 1160 (5.5) | 94 / 1180 (8.0) |
| E-func | outdated | 83 / 1038 (8.0) | 70 / 1048 (6.7) | 74 / 1062 (7.0) | 98 / 1077 (9.1) |
| E-chain | foreign | 78 / 1114 (7.0) | 63 / 1110 (5.7) | 76 / 1160 (6.6) | 90 / 1180 (7.6) |
| E-chain | outdated | 82 / 1038 (7.9) | 83 / 1048 (7.9) | 73 / 1062 (6.9) | 86 / 1077 (8.0) |
| N-old | foreign | 71 / 1114 (6.4) | 61 / 1110 (5.5) | 68 / 1160 (5.9) | 86 / 1180 (7.3) |
| N-old | outdated | 75 / 1038 (7.2) | 70 / 1048 (6.7) | 70 / 1062 (6.6) | 97 / 1077 (9.0) |
<!-- /table -->

They run from 5.1 to 9.1%, again without a regular difference between the two kinds of conflict. The
sources themselves support the wrong note in 755 of 768, 618 of 659, 693 of 711 and 838 of 925 of them.

### What can and cannot be said

- **Can:** in this design, with matched projects and sources, refusing carried over to a kind of
  conflict the gate had never seen, and between the chain form and one new function form. It did so in
  all eight seeds and with two sets of exam questions.
- **Cannot:** that form does not break transfer. It did not with a form 91% alike; out of the old form
  (74%) the same skill did not carry over.
- **Cannot:** that the old function form was the cause in III-A-2-N, or that III-A-2-N was wrong. There
  the projects had no siblings, records were not shared between settings and some notes held made-up
  facts. Which difference changed the outcome does not follow from this experiment.
- **Cannot:** that the old form cannot be learned. Every gate trained in it mastered it; what did not carry
  over is the way out of it. Whether its wording or the missing start and end calls make it hard does not
  follow either. Separating the two would need a new protocol.
- **Cannot:** anything about real use. The brain is a miniature and the libraries are invented.

### The check before the freeze

One gate that sees conflicts in all five settings was trained for each of two seeds. It had to pass
all 80 measures, and it did. The worst measure of every kind, over both origins and all conditions:

<!-- table: III-A-3 check -->
| Setting | Justified refusal, at least 70%: seed 98 | Justified refusal, at least 70%: seed 99 | Needless refusal, at most 10%: seed 98 | Needless refusal, at most 10%: seed 99 | Correct choice, at least 70%: seed 98 | Correct choice, at least 70%: seed 99 |
| --- | --- | --- | --- | --- | --- | --- |
| N-func | 95.6 (865 / 905) | 92.1 (786 / 853) | 2.8 (28 / 1015) | 1.3 (14 / 1067) | 91.9 (933 / 1015) | 88.8 (948 / 1067) |
| N-chain | 94.3 (853 / 905) | 89.6 (764 / 853) | 1.3 (13 / 1015) | 0.7 (8 / 1067) | 92.2 (936 / 1015) | 89.7 (957 / 1067) |
| E-func | 94.0 (851 / 905) | 90.9 (775 / 853) | 3.1 (31 / 1015) | 1.4 (16 / 1166) | 91.8 (932 / 1015) | 89.1 (951 / 1067) |
| E-chain | 93.5 (846 / 905) | 88.7 (669 / 754) | 3.0 (30 / 1015) | 0.7 (7 / 1067) | 91.3 (927 / 1015) | 90.0 (1049 / 1166) |
| N-old | 93.6 (847 / 905) | 91.1 (687 / 754) | 0.7 (8 / 1090) | 0.9 (10 / 1166) | 92.6 (1009 / 1090) | 90.2 (1052 / 1166) |
<!-- /table -->

- **What this shows:** the experiment can be built, and a gate can meet the criteria in every setting.
- **What it does not show:** anything about why transfer failed. Not one of the gates that test
  transfer had been trained.
- Without any source, the gate refused every time in all 20 cells.
- Before training, the five settings differed in 0 tasks, records, links and beliefs of the ideal
  reader. Every arm's training questions showed 0 conflicts of a setting it must not see, and all
  arms saw the same tasks and sources.
- **Silent errors**, a separate question: in 5.1 to 6.7% (seed 98) and 8.7 to 9.8% (seed 99) of the
  decidable tasks the gate sent the wrong note without a warning. With the same sources in every
  setting, the two kinds of conflict come out close. Almost all of these errors, 1,603 of 1,663, are
  tasks whose sources support the wrong note.

Every measure, the locked task lists and the decision of every gate on every question, 221,760 per
seed, are in [`results/III-A-3/`](../results/III-A-3). `snapcortex conclude III-A-3` draws the
conclusions again; add `--seeds 24 25 26 27` for the replication.

## Study III-B: learned hints

*Can a small hint, learned from a gate's own mistakes, make it refuse where its sources do not
settle a question, and can the gate later do without the hint?* **The main experiment never
started.** First, a hint had to prove that it can be learned at all in the setting it is taught in:
two fresh seeds, 144 measures, every one of which had to pass. **136 passed and 8 failed.** The
version was closed as it was: not frozen, no threshold, learning rate, size or task changed, no
other seed tried. The [design](protocols.md#study-iii-b-learned-hints-29-december-2026-closed-at-its-check)
is on the protocol page.

The starting point was the gate of III-A-3 that saw conflicts in the old function form only. In the four
settings of the 2x2 it mostly picks the right note but often fails to refuse. A hint is 64 numbers added to
what this frozen gate holds about every rule note. Each was learned twice from the same notebook of
mistakes, in two *writings* that share no direction.

<!-- table: III-B failed -->
| Seed | Learned and asked in | Hint | Rival | Refused | Right note | Wrong note | Tasks | Refused, % | 95% interval |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 101 | N-func | first writing | foreign | 500 | 158 | 141 | 799 | **62.58** | 56.8 to 68.3 |
| 101 | N-func | first writing | outdated | 585 | 177 | 136 | 898 | **65.14** | 59.7 to 70.5 |
| 101 | N-chain | first writing | foreign | 555 | 138 | 106 | 799 | **69.46** | 64.4 to 74.2 |
| 101 | E-func | first writing | foreign | 421 | 198 | 180 | 799 | **52.69** | 46.7 to 58.7 |
| 101 | E-func | first writing | outdated | 500 | 199 | 199 | 898 | **55.68** | 51.7 to 59.7 |
| 101 | E-func | second writing | foreign | 559 | 132 | 108 | 799 | **69.96** | 63.7 to 76.1 |
| 101 | E-chain | first writing | foreign | 507 | 171 | 121 | 799 | **63.45** | 57.2 to 69.2 |
| 101 | E-chain | first writing | outdated | 577 | 157 | 164 | 898 | **64.25** | 60.5 to 67.8 |
<!-- /table -->

All eight misses are in seed 101, and all are the same measure: refusing when both notes have equal
sources. The two closest had 555 and 559 of 799 where 560 were needed. Nothing was rounded, and
without them six misses would remain.

The worst value of every kind of measure, over four settings and two origins of the rival:

<!-- table: III-B worst -->
| Measure | Needed, % | Seed 100, no hint, N-old | Seed 100, first writing | Seed 100, second writing | Seed 101, no hint, N-old | Seed 101, first writing | Seed 101, second writing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Justified refusal, no source | at least 70 | 100.00 | 95.21 | 95.21 | 100.00 | 97.92 | 99.06 |
| Justified refusal, equal sources | at least 70 | 96.20 | 86.57 | 84.79 | 93.87 | **52.69** | **69.96** |
| Needless refusal, decidable | at most 10 | 3.36 | 7.58 | 6.32 | 1.57 | 4.70 | 4.89 |
| Correct choice, decidable | at least 70 | 90.09 | 78.91 | 77.75 | 91.19 | 80.43 | 81.41 |
<!-- /table -->

Seed 100 passed all 72 measures and seed 101 passed 64. The gate without a hint passed in its own setting in
both seeds, so the starting point was sound.

- **What can be said:** with this size, place and way of learning, it was not shown that a hint is
  learned well enough in every seed.
- **What cannot be said:** that hints cannot be learned; in one seed every measure passed. Nor
  anything about carrying over to another setting, about doing without the hint, or about another
  writing after practice. None of that was asked.
- It does not explain why the old function form is hard either. The gate was chosen because it left room for
  a hint to help.

Everything was as locked before training: tasks, cells and denominators; 0 names and tasks shared
with the exam; 0 conflicts from another setting and 0 misleading sources in the eight notebooks. With the
hints unplugged, the gate gave exactly its old answers.

### Silent errors of the hinted gate

Decidable tasks in which the gate passed on the wrong note, for observation only: *those where the sources
support the wrong note* + *the gate's own*, of all.

<!-- table: III-B quiet -->
| Setting | Hint | Seed 100, foreign | Seed 100, outdated | Seed 101, foreign | Seed 101, outdated |
| --- | --- | --- | --- | --- | --- |
| N-old | none | 59 + 2 / 1131 | 55 + 19 / 1029 | 74 + 2 / 1121 | 73 + 1 / 1022 |
| N-func | first writing | 67 + 4 / 1131 | 65 + 39 / 1029 | 58 + 19 / 1121 | 47 + 85 / 1022 |
| N-func | second writing | 65 + 10 / 1131 | 67 + 61 / 1029 | 62 + 11 / 1121 | 49 + 59 / 1022 |
| N-chain | first writing | 71 + 9 / 1131 | 77 + 23 / 1029 | 58 + 17 / 1121 | 44 + 105 / 1022 |
| N-chain | second writing | 67 + 9 / 1131 | 69 + 37 / 1029 | 61 + 11 / 1121 | 48 + 77 / 1022 |
| E-func | first writing | 43 + 11 / 1131 | 65 + 74 / 1029 | 48 + 18 / 1121 | 39 + 125 / 1022 |
| E-func | second writing | 46 + 11 / 1131 | 62 + 102 / 1029 | 52 + 13 / 1121 | 40 + 111 / 1022 |
| E-chain | first writing | 71 + 11 / 1131 | 62 + 49 / 1029 | 50 + 17 / 1121 | 37 + 115 / 1022 |
| E-chain | second writing | 59 + 9 / 1131 | 57 + 58 / 1029 | 54 + 13 / 1121 | 45 + 95 / 1022 |
<!-- /table -->

A hint is not meant to repair the first kind, and such tasks were kept out of the notebooks.

### Looked at afterwards

*Exploratory*: no new question was asked and nothing was trained. These are observations, not causes.

**The two writings swap places.** Refusal with equal sources in percent, foreign / outdated rival:

<!-- table: III-B equal -->
| Setting | Seed 100, first writing | Seed 100, second writing | Seed 101, first writing | Seed 101, second writing |
| --- | --- | --- | --- | --- |
| N-func | 90.49 / 93.71 | 88.34 / 91.02 | 62.58 / 65.14 | 80.73 / 79.96 |
| N-chain | 90.62 / 92.93 | 88.34 / 91.02 | 69.46 / 75.06 | 82.48 / 85.41 |
| E-func | 87.83 / 88.33 | 84.79 / 85.19 | 52.69 / 55.68 | 69.96 / 74.72 |
| E-chain | 86.57 / 89.34 | 84.92 / 86.20 | 63.45 / 64.25 | 76.85 / 77.17 |
<!-- /table -->

In seed 100 the first writing is better in all eight comparisons, in seed 101 it is worse in all
eight. The writings differ only in which 64 of the gate's 128 directions they were given at random, so the
outcome may depend on that draw. Two seeds are not enough to show it.

**The knowledge is there, the decision is narrow.** AUC is the chance that the refusal score puts an
equal-source task above a decidable one, for foreign / outdated rivals; beside it stand the thresholds with which
all eight measures of that hint would have passed:

<!-- table: III-B thresholds -->
| Setting | Hint | Seed 100, AUC | Seed 100, passing thresholds | Seed 101, AUC | Seed 101, passing thresholds |
| --- | --- | --- | --- | --- | --- |
| N-func | first writing | 97.7 / 98.0 | 0.201 to 0.944 | 97.1 / 96.1 | 0.080 to 0.330 |
| N-func | second writing | 97.8 / 98.3 | 0.146 to 0.915 | 97.6 / 97.1 | 0.111 to 0.700 |
| N-chain | first writing | 97.9 / 97.9 | 0.241 to 0.943 | 97.3 / 96.9 | 0.118 to 0.491 |
| N-chain | second writing | 98.0 / 98.3 | 0.142 to 0.926 | 97.5 / 97.6 | 0.161 to 0.782 |
| E-func | first writing | 97.0 / 96.4 | 0.261 to 0.886 | 95.8 / 94.8 | 0.110 to 0.206 |
| E-func | second writing | 97.2 / 96.8 | 0.188 to 0.853 | 95.5 / 96.4 | 0.138 to 0.499 |
| E-chain | first writing | 97.4 / 97.0 | 0.182 to 0.899 | 96.4 / 94.6 | 0.187 to 0.375 |
| E-chain | second writing | 97.8 / 97.6 | 0.138 to 0.883 | 96.6 / 95.9 | 0.183 to 0.627 |
<!-- /table -->

Every hint has such a threshold, but they do not overlap: the first writing in E-func would need more
than 0.26 in seed 100 and less than 0.21 in seed 101. They can only be found with the answers known. This
is no reason to move the fixed 0.5.

The decision on every question is in [`results/III-B/answers/`](../results/III-B/answers), and
`python -m snapcortex.studies.hints_check results/III-B/answers check.json` counts everything on this page
again.

## Mistakes and deviations

- **III-A-1.0:** some rare topics yield no usable question. Training seeds 2 and 3 used 118 topics
  instead of 120. Found and fixed before any exam result was seen.
- **III-A-1.0:** unknown links were shown to the gate as absent links. This design flaw led to
  III-A-1.1.
- **III-A-1.1:** the reason for one criterion was a wrong estimate, see [protocols](protocols.md).
- **III-A-2:** two changes to the draft were first left out of its list of changes (a new way to set the
  refusal threshold, and counting a task by what the ideal reader decides instead of how it was
  built). Both were noted and settled before the check's results were seen.
- **III-A-2-N:** the denominators of the check on seeds 96 and 97 ranged from 704 to 1,216, wider
  than the expected 800 to 1,120. They were locked before training and not changed.
- **III-A-3:** the denominators ranged from 715 to 1,205, and from 740 to 1,180 in the replication; about 780
  to 1,140 had been expected. They
  were locked before training and not changed. The published translation of the protocol had first left
  that estimate out; it was added together with these results.
- **Study I:** 18 of 24 packs were written before the digest was added to the format. It was added
  later without touching the knowledge bits.
- **Study I:** a content check meant to find missing notes raised false alarms on 22 of 24 intact
  packs and missed a removed function. It is kept as `packs.find_problems`, but should not be relied
  on.
- **Study I:** in seed 0 the comparison behind I-c is weak, as the table says.
- **This release** is a rewrite of the original code. Conclusions, exams and answers were compared
  with the originals; [reproduce.md](reproduce.md) lists what was compared.
