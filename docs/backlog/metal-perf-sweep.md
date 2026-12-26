# Metal has a baseline, but no full sweep

2026-12-27.

**Tag:** metal · perf · **Blocked on:** a Mac

[`m3pro-metal.md`](../perf/devices/m3pro-metal.md) has 27 cells of Qwen3-0.6B,
Qwen3-1.7B and gemma-3-1b at `Q4_K_M`, at depths 0, 4k, 16k and 32k. Owed:

- the rest of the standard shapes: `pp2`, `pp8`, `pp16`, `pp8k@d0` to
  `pp32k@d0`, `pp4k` at depth and `pg2048,256`;
- other formats and families, among them the 4B and 8B models, `Q8_0`, a MoE and
  Qwen3.5 of the July 2026 table (`docs/backends/metal.md` before this item was
  cut down);
- Q2_K and Q3_K with `kernels.metal.kquant_native` on and off: both read
  natively by default, though pull request 45 measured native 2% and 8% slower.

`scripts/metal-baseline.py` measures a list of cells on a Mac.
`infr compare --standard` counts each process's first repetition, which on Metal
can be ten times slower than the rest (`Qwen3-0.6B` `pp4@d4k`: 10 against 130
t/s), and reads the load from `/proc`, which macOS does not have.
