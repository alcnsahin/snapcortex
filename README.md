# Snapcortex

**Small brain. Snap-in knowledge.**

![Diagram: topic packs snap into a memory network, a gatekeeper picks notes or abstains, and a small brain writes code.](docs/images/snapcortex-architecture.png)

[![tests](https://github.com/alcnsahin/snapcortex/actions/workflows/ci.yml/badge.svg)](https://github.com/alcnsahin/snapcortex/actions/workflows/ci.yml)
[![licence](https://img.shields.io/badge/licence-Apache--2.0-blue)](LICENSE)

Can a very small language model do a job it was never trained for, if the knowledge for that job is
plugged in as a file? Snapcortex is a set of small, fully reproducible experiments on that
question. A 1.2-million-weight transformer, "the brain", learns only *how to use* notes. What it
knows about a topic lives outside it, in a **pack**: notes written in the brain's own vectors,
linked into an associative network. Snap a pack in and the brain can write working code for
libraries it has never seen. Take it out and the ability is gone.

> **Read this first.** Everything here was measured with a miniature brain, invented libraries and
> small integers. All trained models descend from **one** starting brain, and each study has one
> exam design. Nothing has been tried on a real language model or on real software projects. These
> are research results about a mechanism, not a tool for your code base.

## See it work

```bash
git clone https://github.com/alcnsahin/snapcortex
cd snapcortex
pip install -e ".[brain]"      # Python 3.11 or newer; a CPU is enough
snapcortex demo
```

```text
Plugged in topic 35: 80 notes and 530 links in 5,010 bytes. The brain has never seen these libraries.

project bupdan: increase every item by 1, then turn the list around
  with the pack     tiktum(tiktum(x).molpul(1).zelsir()).lazmus().zelsir()
                    passed
  without the pack  parkel(sanboz(1,x))  (name)
...
Correct with the pack: 5 of 5. Without it: 0.
```

The names, the call style and the way numbers are passed are all invented, so the only way to be
right is to use the pack. The code is really run: "passed" means six inputs gave the right output.
These five two-step tasks are easy ones; the tables in [docs/results.md](docs/results.md) show what
happens with longer tasks.

## What we found

Every criterion was written down before the final runs, and failures are reported next to
successes. Studies III-C, III-A-1.0, III-A-1.1, III-A-2-N and III-A-3 were each repeated with four new
training seeds.

<!-- table: headline -->
| Study | Supported | Not supported |
| --- | --- | --- |
| **I.** Plug-in packs | The brain's own record of a topic shrinks 21 times (median) and works in a separate session. Programs carry over to other topics | Smaller than plain text. It is not: only 8 of 24 packs are, and the alphabets take another 7.2 MB |
| **II.** Growing language | New signs carried in a pack raise a never-seen notation from 0% to 52% when the correct notes are given, without touching the brain | Reliable gains on new combinations of familiar traits, or with notes recalled by the network |
| **III-C.** Conflict training | The brain learns to follow the right one of two rules: +59.3 points, +62.0 in the replication, on tasks where the notes settle which is right | Transfer to another kind of conflict; knowing when the notes are not enough |
| **III-A-1.0.** The gatekeeper | Success +22.9 points and silent errors -8.5; replication +23.1 and -8.8 | No cost on clean tasks: it refuses needlessly when a note's source is unknown |
| **III-A-1.1.** Missing sources | Needless refusals nearly vanish (at most 2.6% in any seed) | **The main claim.** When two function notes clash and neither source is known, the gate abstains in only 0% to 59% of cases; the criterion was 70% |
| **III-A-2.** An unseen kind of conflict | Nothing: the main experiment never started | **Its own check.** The gate must first be able to refuse when it has seen every kind; 3 of 48 measures failed, all on function names |
| **III-A-2-N.** Near transfer | The skill can be learned: a gate trained on both kinds of conflict passed 64 of 64 measures, and 64 of 64 in the replication | **The main claim.** In the kind of conflict it had never seen, the gate refused at most 12.7% of the tasks its sources leave open, and at most 34.0% in the replication; the criterion was 70% |
| **III-A-3.** Kind or form? | In a new design with matched settings, refusing carried over in 12 of 12 transitions: to an unseen kind, to one new function form close to the trained one, and to both; 12 of 12 in the replication | **Explaining III-A-2-N.** The bridge did not reproduce its failure in both directions. Out of the old function form, 2 of 2 transitions failed, both times |
| **III-B.** Learned hints | Nothing: the main experiment never started | **Its own check.** A hint must first be learnable where it is taught, in every seed; 8 of 144 measures failed, all in one of two seeds |
<!-- /table -->

**Newest result: III-B, closed at its check.** Can 64 learned numbers, plugged into a finished gate,
teach it to refuse? Before that experiment could start, a hint had to be learned well enough in the
very setting it was taught in. In one seed all 72 measures passed, in the other
[8 of 72 failed](docs/results.md#study-iii-b-learned-hints), so it did not start and nothing was
loosened. That does not mean hints cannot be learned, and it says nothing about transfer.

**The study before it: III-A-3.** In a design that varies the kind of conflict and the form of the library
separately, with everything else kept equal, a gate trained in one of the four settings also refused
in the other three: [12 of 12 transitions passed](docs/results.md#study-iii-a-3-kind-or-form). The
replication, with new seeds and new exam questions, reached all 16 decisions again. Two limits
belong to it. The new function form resembles the trained one closely, and the narrowest pass was
70.4% where 70% was needed (83.6% in the replication). With the older function form the skill did
not carry over in one direction and stayed inconclusive in the other, both times. So the experiment
does **not** explain the failure below, and says so by rules fixed
[beforehand](docs/protocol-III-A-3.md).

**What III-A-3 followed up: III-A-2-N.** Does a gate that has learned to refuse in one kind of conflict also
refuse in another it has never seen? [Not with this method](docs/results.md#study-iii-a-2-n-near-transfer).
Choosing the right note mostly carried over, refusing did not. The replication came to the same main
result; in two of its four seeds a part of the skill did cross over in one direction, too little and
too unreliably to count on. The [frozen protocol](docs/protocol-III-A-2-N.md) and the programs were
published before any result was reported.

Three findings we did not expect:

1. **Compression was not where the gain came from.** Compressed packs beat the full-size topic only
   because the search also chose better links and recall settings. Shortening the notes itself costs
   3 to 7 points.
2. **Most silent errors were not caused by contradictions.** They came from correct notes that were
   not needed for the task. The gate cuts silent errors mostly by *not sending* those.
3. **Choosing well and knowing when not to choose are separate skills.** Several models learned the
   first without the second.

Known defect: the part of the gate that decides to refuse can stop learning if its starting numbers
are unlucky. That happened in seed 1 of both gate studies. Their code is kept as it was used, and the
defect is described in [docs/results.md](docs/results.md#a-known-defect-in-the-gate). The gate of
III-A-2-N, `TransferGate` in [`transfer.py`](src/snapcortex/transfer.py), is corrected.

## How it fits together

```text
 notes ──write──▶ vectors + address ──▶ associative network ──compress──▶ pack (.scx)
                                              │
 task ──split into steps──▶ cues ──recall─────┘
                                              ▼
                        recalled notes ──▶ gatekeeper ──▶ brain ──▶ program ──▶ code, really run
                                              │
                                              └──▶ "not enough information"
```

| Part | Where | What it does |
| --- | --- | --- |
| Invented libraries | [`library.py`](src/snapcortex/library.py), [`notes.py`](src/snapcortex/notes.py) | Working mini-APIs with random names and rules, tasks for them, and a judge that runs the answers |
| Brain | [`brain.py`](src/snapcortex/brain.py) | Writes a note as four vectors plus an address, and writes code from recalled vectors |
| Associative network | [`network.py`](src/snapcortex/network.py) | Recall by similarity and by links; NumPy only, usable on its own |
| Packs | [`packs.py`](src/snapcortex/packs.py), [`compression.py`](src/snapcortex/compression.py) | Write, check, open and plug topics; search for a smaller form |
| Own words and new signs | [`coder.py`](src/snapcortex/coder.py), [`signs.py`](src/snapcortex/signs.py) | Programs as 16-bit words; signs for notations the brain never saw |
| Conflicts | [`conflicts.py`](src/snapcortex/conflicts.py), [`reading.py`](src/snapcortex/reading.py) | Contradicting notes, and a solver that says what can be concluded from them |
| Gatekeeper | [`gate.py`](src/snapcortex/gate.py), [`sources.py`](src/snapcortex/sources.py) | Chooses the notes to pass on from their record and links, or refuses |
| Near transfer | [`transfer.py`](src/snapcortex/transfer.py) | Conflicts that differ in one kind of fact, the arms of III-A-2-N and the corrected gate |
| Kind or form | [`factors.py`](src/snapcortex/factors.py) | One question written in five settings that differ only in what clashes and in the form of the library (III-A-3) |
| Studies | [`studies/`](src/snapcortex/studies) | Exams, statistics and the programs that draw the conclusions |

## Check it yourself

```bash
snapcortex verify                            # digests of all weights and packs
snapcortex conclude III-A-1.1                # conclusions from the recorded answers (NumPy only)
snapcortex conclude III-A-1.1 --seeds 4 5 6 7
snapcortex conclude III-A-3                  # the newest study
snapcortex info packs/*.scx                  # what is in the packs
pip install -e ".[brain,dev]" && pytest      # the tests; about two minutes
```

[docs/reproduce.md](docs/reproduce.md) shows how to take the exams again and train the models, and
says what this first release does not contain.

## Documents

- [How it works](docs/how-it-works.md): the parts and why they are built this way
- [Protocols](docs/protocols.md): questions, criteria and rules fixed before the runs
- [Protocol III-A-2-N](docs/protocol-III-A-2-N.md): near transfer, frozen before its results
- [Results](docs/results.md): all conclusions with every seed, limits and mistakes
- [Pack format](docs/pack-format.md): the `.scx` file, byte by byte
- [Reproducing the studies](docs/reproduce.md)

## Contributing

Ideas, criticism and failed replications are as welcome as code. [CONTRIBUTING.md](CONTRIBUTING.md)
lists [first tasks](CONTRIBUTING.md#first-tasks) that can be done in an evening and the
[open questions](CONTRIBUTING.md#open-questions), above all: does any of this survive a real
language model and a real library?

## Licence and citation

Code, weights, packs and recorded answers are under the [Apache License 2.0](LICENSE). If you use
them in research, please cite the repository; [CITATION.cff](CITATION.cff) has the details.
