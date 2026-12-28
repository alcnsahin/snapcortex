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
was not changed.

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

## Mistakes and deviations

- **III-A-1.0:** some rare topics yield no usable question. Training seeds 2 and 3 used 118 topics
  instead of 120. Found and fixed before any exam result was seen.
- **III-A-1.0:** unknown links were shown to the gate as absent links. This design flaw led to
  III-A-1.1.
- **III-A-1.1:** the reason for one criterion was a wrong estimate, see [protocols](protocols.md).
- **Study I:** 18 of 24 packs were written before the digest was added to the format. It was added
  later without touching the knowledge bits.
- **Study I:** a content check meant to find missing notes raised false alarms on 22 of 24 intact
  packs and missed a removed function. It is kept as `packs.find_problems`, but should not be relied
  on.
- **Study I:** in seed 0 the comparison behind I-c is weak, as the table says.
- **This release** is a rewrite of the original code. Conclusions, exams and answers were compared
  with the originals; [reproduce.md](reproduce.md) lists what was compared.
