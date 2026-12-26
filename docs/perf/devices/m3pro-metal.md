# Apple M3 Pro (Apple GPU, 18 cores, 18 GB unified) — Metal

| Row                  | Value                                                                                                       |
| -------------------- | ----------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Apple M3 Pro integrated GPU, 18 cores (`system_profiler SPDisplaysDataType`)                                |
| Device memory        | unified with the host's 18 GB; Metal's recommended working set not recorded                                 |
| Host                 | Apple M3 Pro, 12 CPU cores (MacBook Pro `Mac15,7`); LPDDR5, configured speed and channel count not recorded |
| Driver               | Metal of macOS 26.7.1                                                                                       |
| OS                   | macOS 26.7.1 (25G241)                                                                                       |
| Owner                | the M3 Pro MacBook Pro                                                                                      |
| Last full sweep      | none yet; 27 cells of three models, 2026-12-27 at `c57c20e6`; llama.cpp `7b923e60a`                         |

## Lagging (infr/llama < 1.0)

| Model         | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp512@d0   | 4,085.8  | 4,472.4       | 0.914      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@d4k    | 130.4    | 397.7         | 0.328      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d16k | 451.8    | 812.2         | 0.556      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@d16k   | 38.8     | 164.7         | 0.236      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d32k | 232.5    | 398.2         | 0.584      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp4@d32k   | 20.1     | 72.0          | 0.280      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d0   | 1,565.3  | 1,662.6       | 0.942      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@d4k    | 100.3    | 245.6         | 0.408      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d16k | 381.5    | 618.0         | 0.617      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@d16k   | 35.7     | 131.8         | 0.271      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d32k | 210.2    | 339.6         | 0.619      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp4@d32k   | 19.3     | 64.4          | 0.299      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d0   | 2,797.2  | 3,115.4       | 0.898      | 1   |
| gemma-3-1b-it | Q4_K_M | tg128@d0   | 121.0    | 122.5         | 0.988      | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@d4k    | 275.2    | 404.4         | 0.680      | 1   |
| gemma-3-1b-it | Q4_K_M | tg64@d4k   | 111.8    | 118.9         | 0.940      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d16k | 1,874.9  | 2,462.4       | 0.761      | 1   |
| gemma-3-1b-it | Q4_K_M | pp4@d16k   | 243.9    | 370.0         | 0.659      | 1   |
| gemma-3-1b-it | Q4_K_M | tg256@d16k | 98.3     | 112.6         | 0.873      | 1   |

## Winning (infr/llama >= 1.0)

| Model      | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ---------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B | Q4_K_M | tg128@d0   | 209.7    | 201.9         | 1.039      | 1   |
| Qwen3-0.6B | Q4_K_M | tg64@d4k   | 123.2    | 117.6         | 1.048      | 1   |
| Qwen3-0.6B | Q4_K_M | tg256@d16k | 54.3     | 46.1          | 1.176      | 1   |
| Qwen3-0.6B | Q4_K_M | tg256@d32k | 31.1     | 22.8          | 1.361      | 1   |
| Qwen3-1.7B | Q4_K_M | tg128@d0   | 101.9    | 98.0          | 1.040      | 1   |
| Qwen3-1.7B | Q4_K_M | tg64@d4k   | 76.4     | 73.3          | 1.041      | 1   |
| Qwen3-1.7B | Q4_K_M | tg256@d16k | 42.6     | 37.3          | 1.143      | 1   |
| Qwen3-1.7B | Q4_K_M | tg256@d32k | 27.0     | 20.6          | 1.309      | 1   |

The index — what a column means, how to rebuild the oracle and rerun a sweep,
and one summary per device — is [`../results.md`](../results.md).

### Runs

- **Run 1 — 2026-12-27, a baseline of three dense models at `Q4_K_M`.**
  - infr: release build at `c57c20e6`, Rust 1.101.0.
  - llama.cpp: `7b923e60a` (tag b13368), built from source
    (`cmake -B build -DCMAKE_BUILD_TYPE=Release`), Metal device `MTL0`.
  - Commands, one process per round, by `scripts/metal-baseline.py`:
    `infr bench MODEL --dev metal -p P -n N -d D -r 4 --json` and
    `llama-bench -m MODEL -dev MTL0 -ngl 99 -fa auto -p P -n N -d D -r 4 -o json`;
    f16 KV for both.
  - Arm order: llama.cpp, infr, infr, llama.cpp, 5 s apart. Reps: 4 a process,
    the first dropped, so 6 counted a side; the figure is their mean, and the
    ratio is of the unrounded means.
  - Spread between a tool's two rounds: at most 1.4% for infr and 2.2% for
    llama.cpp (`Qwen3-0.6B` `pp4@d4k`).
  - Ubatch: infr 1,024 rows (its default here), llama-bench its 512-row default.
  - Load: 1-minute load 0.1 to 3.1 at the process starts; mains power, low power
    mode off, no thermal or performance warning from `pmset -g therm`.
    llama.cpp's `pp512@d0` on `Qwen3-0.6B`, run before and after each of the
    four blocks, stayed between 4,467 and 4,476 t/s.
  - Display off. With it on, six cells of `gemma-3-1b-it` measured 2.8% to 4.4%
    lower, for both tools alike.
  - Not run: `gemma-3-1b-it` at d32k (context: it is trained for 32,768 tokens);
    `pp2`, `pp8` and `pp16`, `pp8k@d0` to `pp32k@d0`, `pp4k` at depth and
    `pg2048,256` for all three (time).
