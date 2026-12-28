# How it works

The aim is a small model that knows little by itself and becomes useful for a topic when knowledge
about that topic is plugged in. To study this cleanly, everything the model could have memorised
was removed, and every part was made small enough to train on a CPU.

## A world nobody has seen

`library.py` invents Python libraries. Each is real and runs, but everything about it is random:

- **names** such as `molpul`, built from syllables; one fifth of all names is reserved for exams
  and never occurs in training,
- **call style**: `f(x, 3)` or `f(3, x)`, or a chain `start(x).f(3).end()`; a third style,
  `x >> f(3)`, never occurs in training,
- **number convention**: numbers are passed as they are, one larger than meant, or as text.

A task is a sentence such as *"increase every item by 1, then turn the list around"*. An answer is
one line of code. It is parsed, run on six inputs and compared with a reference, which gives five
outcomes: passed, invalid syntax, unknown name, wrong call, or **wrong**. The last one is a *silent
error*: the code runs without complaint and the result is false. Silent errors are counted
separately everywhere, because in practice they do the most harm.

Three kinds of notes describe a library: one **rule** note (style and number convention), one note
per **function**, and one note per **project** saying which library it uses. A function note does
not say which library it belongs to. That becomes important later.

## The brain

`brain.py` is a transformer with 1.2 million weights, two encoder and four decoder layers, 128 wide.
It does two things:

- **It writes.** A note becomes four vectors of 128 numbers (its content) and one vector of 64
  numbers (its address). From then on the text is not needed.
- **It thinks.** The vectors of recalled notes are placed in front of a task, and the brain writes
  the code token by token.

It is trained on endless new libraries to write code from notes, to read its own notes back, and to
give a note and a step that asks for it similar addresses. Facts about a particular library are
useless in training, because no library occurs twice. What remains is the skill of using notes.

## The associative network

`network.py` stores the notes of a topic. It needs only NumPy and does not know what a note is.

Recall has two stages, loosely after spreading-activation models of human memory:

1. Each step of the task wakes the notes with similar addresses. A cue that fits many notes equally
   well divides its strength among them.
2. Activity spreads along the links for a few hops. A note with many links divides what it passes
   on. The notes that receive the most activity, plus a little for plain similarity, are recalled.

Links appear between notes experienced together, and grow or fade with use. This is why the rule of
the right library can be recalled although the task never mentions it: the functions it is linked
to were woken.

## Packs

`compression.py` searches for a smaller form of a topic. Every kind of note can be stored as plain
rounded numbers or as a **code**: 16 to 384 bits written by a small learned encoder. There are two
such alphabets, a linear one for long codes and a deeper one for short codes. Addresses can be
rounded down to one bit per number or recovered from the code, links can be dropped, and recall
settings changed. The search tries a change, solves tasks with the result, and undoes changes that
break too many. Nothing tells it which information matters; it only sees whether programs work.

The result is a `.scx` file with a digest ([format](pack-format.md)). Opening it needs the brain and
the alphabets, but not the program that made it. Several packs can be plugged in side by side.

## Own words, and new signs

`coder.py` lets the brain write a program as one 16-bit word per step instead of code. The words get
their meaning in training only; they name an operation and a number, not a function. When a program
is run, each word is turned into a call using the notes that are plugged in at that moment, so the
same program can run with another topic's pack.

`signs.py` extends the language without changing the brain. A **sign** is a small set of trainable
vectors: four for meaning, placed in front of the notes, and one for a new spelling. They are
derived from 30 correct examples and refined on the brain's own successful attempts, and take 361
bytes in a pack.

## Conflicts

Recalled notes can contradict each other: two number conventions, or two functions that do the same
job. `conflicts.py` generates such cases and contains a **solver** that lists every program
consistent with a set of notes, assuming that a project uses one library. It sorts cases into

- *unique*: exactly one program fits, so a careful reader can be right,
- *ambiguous*: several fit, and only a guess is possible,
- *incomplete*: something needed is missing,
- *misleading*: one program fits and it is wrong; no reader could notice.

A model should answer the first and refuse the next two. Every unanswerable exam question has an
answerable twin that differs in one note, so refusing at every sign of a conflict earns nothing.

## The gatekeeper

Even a perfect reader cannot decide an ambiguous case from the notes alone. `gate.py` adds a second,
separate network of 0.78 million weights that sees where notes come from:

- **links**: which notes were experienced together,
- **record**: how many of a note's last 12 uses led to working code,
- **tag**: whether the note belongs to this project (used only as a control; the main gate does not
  see it).

It picks one note per step and one rule, passes only those to the brain, and can refuse. Records are
earned, not assigned: the brain solves 12 tasks with each note, the code is run and successes are
counted.

Two kinds of wrong notes make each source necessary. A **foreign** note is perfectly good in its
own project, so its record looks fine and only links or the tag give it away. An **outdated** note
comes from the same project before a change, so only its record gives it away.

`sources.py` studies what happens when this information is missing. Its **ideal reader** knows how
records and links are generated and computes how likely each note is to be right from what is still
visible. It sets the training labels and marks which questions deserve a refusal.

## Exams

`studies/asking.py` keeps answers independent: weights are frozen, a question's only memory is its
own notes, twins never share a batch, and a sample of questions is asked again alone to confirm
that batching changes nothing. `studies/statistics.py` treats topics and seeds, not single tasks, as
the units of evidence. Conclusions are drawn by programs (`*_decide.py`) that read only the
recorded answers.
