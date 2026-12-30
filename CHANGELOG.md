# Changelog

## Unreleased

- Study III-B (learned hints), closed at its check before the freeze: 136 of 144 measures passed. With
  locks, leakage checks, notebooks and every decision. The programs are `hints`, `training.hints`,
  `studies.hints_exam` and `studies.hints_check`.
- Results of III-A-3, seeds 20 to 23: all 12 transitions of the 2x2 passed, within the limit on form
  that the protocol fixes; the bridge did not reproduce the failure of III-A-2-N in both directions, so
  nothing is said about its cause. With locks, leakage checks, counts and the decision of every gate on
  every question; `snapcortex conclude III-A-3` draws the conclusions again.
- The replication of III-A-3, seeds 24 to 27 with new exam questions, reported separately: all 16
  decisions are the same.
- Protocol III-A-3-1.0 (does the kind of conflict or the form of the library break transfer?), frozen
  and published while the experiment was running. With its decision program,
  `studies.factors_decide`, the measurements made before training and the check before the freeze
  (80 of 80 measures).
- The programs of III-A-3: `factors` (one question in five settings, arms), `training.factors`,
  `studies.factors_leakage` and `studies.factors_exam` (exam, lock, check before the freeze).
- Protocol III-A-2-N-1.0 (near transfer), frozen and published before its results.
- Results of III-A-2-N, seeds 0 to 3: refusing did not transfer to an unseen kind of conflict (S-a and
  S-b not supported in both tests, S-c inconclusive, S-d supported). With locks, leakage checks, the
  counts of every cell and the decision and refusal score of every gate on every question;
  `snapcortex conclude III-A-2-N` draws the conclusions again from those.
- The replication of III-A-2-N, seeds 4 to 7, reported separately: near transfer again not shown. Five
  of seven decisions are the same; S-b and S-d became inconclusive with the number rule held out.
- Corrected: the 24 packs hold 9 conflicts of the two studied kinds in 7 of 1,200 natural tasks. The
  results page had said 9 tasks.
- Results of the checks that led to it, failures included: III-A-2 (closed, 45 of 48 measures),
  III-A-2-N 0.2 (31 of 32) and 0.3 (32 of 32), with counts, locked task lists and leakage checks.
- The programs of III-A-2-N: `transfer` (questions, arms, corrected gate), `training.transfer`,
  `studies.transfer_leakage`, `studies.transfer_exam` (exam, lock, check before the freeze) and
  `studies.transfer_decide` (conclusions). The gates of the older studies are unchanged.
- `earn_records` accepts other levels of success for outdated notes, and topics can carry a label.
- Type annotations fixed for NumPy 2.6.

## 0.1.0 (28 December 2026)

First public release.

- Library: invented worlds, brain, associative network, alphabets, packs, symbolic coder, signs,
  conflict solver, gatekeeper, ideal reader for missing sources.
- Recorded results, protocols and decision programs of five studies: I-1.0, II-1.0, III-C (protocol
  III-1.0), III-A-1.0 and III-A-1.1, the last three with an independent replication.
- Weights of the brain, both alphabets, the coders and the gates needed for seed 0 of III-A-1.1; 24
  topic packs and 8 packs with new signs.
