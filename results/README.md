# Recorded results

| Folder | Content |
| --- | --- |
| `I-1.0/` | Study I. `compression-S`, `fidelity-S` and `program-length-S` for seeds 0 to 3; `transfer`, `ablation`, `integrity` and `language` for all packs |
| `II-1.0/` | Study II, one file per seed |
| `III-C/`, `III-A-1.0/`, `III-A-1.1/` | `answers/`: the outcome of every exam question. `conclusions-seeds-*.json`: what the decision programs concluded. `*.csv`: measures of every condition |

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

Key and column names were translated from Turkish for this release; the values are unchanged.
