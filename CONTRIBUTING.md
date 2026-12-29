# Contributing

Thank you for looking. Snapcortex is young research, so a well-argued objection is worth as much as
a patch.

## First tasks

Each is small, needs only a CPU, and has a clear end.

1. **Try another machine.** So far the tests have run on Linux with x86-64 only. Run `pytest` and
   `snapcortex exam I-1.0 --seed 0 --out i.json` on macOS, Windows or ARM and report what differs
   from `results/I-1.0/program-length-0.json`.
2. **Fewer false alarms.** `packs.find_problems` warned about 22 of 24 intact packs and missed a
   removed function. Done when it stays silent on the 24 published packs and notices any single
   function note that is taken out.
3. **Show a pack.** `snapcortex info` prints numbers. Add an option that draws a pack's network, its
   three kinds of notes and their links, as an SVG without new dependencies.
4. **Bring back a side analysis.** Programs written with one pack and run with another
   (`results/I-1.0/transfer.json`) are recorded, but the script is not in this release. Write it on
   top of `coder.write` and `coder.run`, and compare with the recorded 69.4% and 65.3%.
5. **Faster conclusions.** `snapcortex conclude III-A-1.1` takes about ten seconds, most of it
   sorting in `AnswerTable.distinct`. Make it faster without changing a digit; the tests will tell.
6. **A second unseen notation.** Signs were tested on `x >> f()`. Add another library style, for
   example keyword arguments, and see whether 30 examples are enough again.

Open an issue before you start, so that nobody does the same work twice.

## Open questions

1. **A real language model.** Does any of this hold when the brain is a pretrained model of 1 to 3
   billion weights that reads its own vectors instead of text?
2. **A real library.** Packs made from the documentation of an actual library, tested by running
   code against it.
3. **Another starting brain.** All eight seeds share one. Do the conclusions survive a second?
4. **Records from use.** The published packs hold links but no records of success. What happens when
   a pack earns them slowly and unevenly?
5. **Beyond small integers.** Decimals, units, dates, text.
6. **Knowing the limits.** Choosing was learned everywhere, refusing much less, and it did not reach
   an unseen kind of conflict well enough in any of eight seeds, though a part of it did in two
   (III-A-2-N). Why, and why only there? III-A-3 is running: it varies the kind of
   conflict and the form of the library separately; so far they changed together.

If you try one of these and it fails, please open an issue with the numbers. We publish failures.

## Setting up

```bash
pip install -e ".[brain,dev]"
pytest                              # about two minutes
ruff check . && ruff format --check .
mypy
python scripts/tables.py --check    # documents match results/
```

## Code

- Python 3.11+, typed; `mypy --strict` and `ruff` must pass.
- Every new behaviour needs a test that fails without it. A bug fix starts with that test.
- `network.py`, the decision programs and `snapcortex conclude` must keep working with NumPy alone.
- Prefer deleting to configuring. An option that no study uses does not belong here.
- **Do not change what a finished study did.** Code that produced published results stays as it was,
  even where it has a flaw. Document the flaw and add the better version beside it. Files in
  `results/` are never edited.
- Do not use pickle for data or weights: `safetensors`, `.npz` without pickling, and `.scx` only.

## Studies

A new study needs, in this order: a protocol with its question, arms, exam, criteria for
"supported" and "not supported", and the random seeds; then the decision program; then the runs. The
protocol is merged before the first run and does not change afterwards. Report every seed, keep
replications apart, and mark everything else as exploratory.

## Pull requests

Keep them small and say what a user would notice. By contributing you agree that your work is
licensed under the Apache License 2.0, as section 5 of the licence says. Be kind; criticise work, not
people.
