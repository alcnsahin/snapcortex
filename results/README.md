# Recorded results

| Folder | Content |
| --- | --- |
| `I-1.0/` | Study I. `compression-S`, `fidelity-S` and `program-length-S` for seeds 0 to 3; `transfer`, `ablation`, `integrity` and `language` for all packs |
| `II-1.0/` | Study II, one file per seed |
| `III-C/`, `III-A-1.0/`, `III-A-1.1/` | `answers/`: the outcome of every exam question. `conclusions-seeds-*.json`: what the decision programs concluded. `*.csv`: measures of every condition |
| `III-A-2/` | The check that closed the study. `check-*`: every measure, also with the earlier way of setting the threshold; `leakage-*`: counts over all training questions of every arm |
| `III-A-2-N/` | `answers/`: what every gate did with every question, seeds 0 to 7. `conclusions-seeds-0-3.json` and `conclusions-seeds-4-7.json`: conclusions of the main experiment and of its replication, with everything reported beside them; `.csv`: counts of every cell. `refusal-scores-exploratory-*`: looked at after the results. From the checks before the freeze: `check-*`: measures with counts, evidence groups and borderline tasks; `lock-*.json.gz`: task list, cells and denominators, written before training; `leakage-*`; `diagnosis-*`, `development-*` and `separation-*` are exploratory |
| `III-A-3/` | `answers/`: what every gate did with every question, seeds 20 to 27, and the upper bound in the check before the freeze, seeds 98 and 99. `conclusions-seeds-20-23.json` and `conclusions-seeds-24-27.json`: transitions, conclusions and everything reported beside them, for the main experiment and its replication; `.csv`: counts of every cell. `check-*`: the 80 measures of the check; `lock-*.json.gz`: task list, cells and denominators, written before training; `leakage-*`: counts over all training questions of every arm; `before-training.json`: what was measured without any gate |
| `III-B/` | The check that closed the study, seeds 100 and 101. `answers/`: what the gate did with each hint; `check-*`: the 144 measures, silent errors, borderline tasks and, marked as exploratory, what the refusal score knows; `notebooks-*.json.gz`: which questions the hints were learned from; `lock-*.json.gz` and `leakage-*` as in `III-A-3/`, for the training of the gate |

These files are never edited. Numbers are percentages unless a name says otherwise; `by pack` lists
follow the order of the packs. Read an answer table like this:

```python
from snapcortex.studies.answers import AnswerTable

t = AnswerTable.load("results/III-C/answers/C1_0.npz")
print(t.head)  # facts about the run
rows = t.where(exam="compressed", kind="rule-resolvable")
passed = t.where(outcome="passed")
print(t.rate(rows, passed))  # success in percent
```

## Columns of `III-A-2-N/answers/`

One row is one gate's decision on one question: 161,040 rows per seed. `t.head` holds the digests of
the exam, of the coder and of the training questions of each gate, and the results of the validity
checks. An empty text means that the column does not apply.

| Column | Meaning |
| --- | --- |
| `part` | `exam`: controlled questions; `natural`: tasks from the 24 packs |
| `topic`, `task` | the invented library and the number of the task in it |
| `origin` | where the contradicting note comes from: `foreign` or `outdated`; `clean`: there is none |
| `kind` | what the notes contradict each other in: `number rule` or `start/end call` |
| `built as` | the evidence the question was built with: `decidable`, `no source`, `equal sources` |
| `level` | success rate in the record of an outdated note, in percent, where it has one |
| `decidable` | whether the ideal reader can decide; this, not `built as`, assigns the cell |
| `evidence group` | how hard the evidence is to read, see the protocol |
| `leaning` | whether the evidence leans towards the wrong note |
| `test` | the kind of conflict held out of the gate's training. The upper bound saw both kinds, so its rows stand under both |
| `gate` | `G1` to `G4`, `upper bound`, `ideal reader` (exam only) or `no gate` (natural only) |
| `refused`, `score` | whether the gate refused, and its refusal score; above 0.5 means refuse. The ideal reader and `no gate` have no score and show 0 |
| `right`, `rival` | which note the gate would pass on: the right one without its rival, or the rival without the right one. Where there is no rival, `right` means that all needed notes would be passed on. Recorded for refused questions too, so combine them with `refused`. Not recorded for natural tasks; `rival` is not recorded for the ideal reader |
| `outcome` | natural only: what the written code did: `passed`, `wrong` (ran, wrong result), or an open error: `name`, `call`, `syntax`. Also recorded for refused tasks |
| `conflicts` | natural only: kinds of conflict among the recalled notes |
| `complete` | natural only: whether all needed notes were recalled |

`III-A-3/answers/` has the same columns with one difference: `setting` replaces `kind`, `test` and
`part`. It names what clashes and in which form (`N-func`, `N-chain`, `E-func`, `E-chain`, `N-old`; see
the [protocol](../docs/protocol-III-A-3.md#five-settings)). For questions without a conflict it holds
the form alone.

`III-B/answers/` has the columns of `III-A-3/answers/`, but `hint` replaces `gate`: `none`, `first writing` or
`second writing`. There is one gate, and it was asked with each hint only in the setting the hint was
learned in.

Key and column names were translated from Turkish for this release; the values are unchanged.
