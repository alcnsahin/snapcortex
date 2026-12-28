# Security

- **Written code is run.** `library.execute` parses an answer, allows only calls with plain
  arguments, and gives it no built-ins. That suits answers from the miniature brain. It is **not a
  sandbox**: do not use it to run code from people or from other models.
- **Files.** Weights are `safetensors` and recorded answers are `.npz` read without pickle, so loading
  them runs no code. The digest in a pack detects damage. It does not prove who made the pack.
- **Knowledge can be wrong or hostile.** A pack changes what the brain writes. Treat packs from
  others like any other untrusted input.

Please report a vulnerability privately with *Security → Report a vulnerability* on GitHub instead
of opening an issue.
