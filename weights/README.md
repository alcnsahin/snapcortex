# Weights

All files are `safetensors` with 32-bit floats. `snapcortex verify` checks them against
`SHA256SUMS`.

| File | What it is |
| --- | --- |
| `brain.safetensors` | the brain: 1.2 million weights, trained on tasks of up to 3 steps |
| `brain-long-text.safetensors` | the same brain trained further on tasks of up to 8 steps, writing ordinary code (Study I) |
| `codec-linear.safetensors`, `codec-short.safetensors` | the two alphabets |
| `coder.safetensors` | the coder that writes 16-bit words; the start of all III-C arms |
| `conflict/c1_0.safetensors` | coder after conflict training: arm C1, seed 0 |
| `gates/*_0.safetensors` | gates of III-A-1.1, seed 0; `record+links` is the main gate of III-A-1.0 and arm E0 |

They were trained on invented libraries only; no text, code or data from anywhere else was used. The
models are useful for the experiments here and for nothing else.
