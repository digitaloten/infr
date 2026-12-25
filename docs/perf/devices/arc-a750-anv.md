# Intel Arc A750 (DG2, Xe1, 8 GB) — Mesa ANV

| Row                  | Value                                                                                                                                                                                                                                                                                                                                                |
| -------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| GPU and architecture | Intel(R) Arc(tm) A750 Graphics (DG2), `IntelXe1`, PCI id `8086:56a1`, subsystem id `8086:1021`, 28 Xe-cores (`infr tune show --json`); 48 KB shared memory, subgroup 8–32, no 16×16×16 cooperative matrix; int8 dot accelerated; maximum GPU clock 2,400 MHz and power limit 190 W, read 2026-12-26                                                  |
| Device memory        | 8,522,825,728 B (7.94 GiB) device-local, not unified (`infr tune show --json`); 8 GiB PCI BAR window, Resizable BAR on; PCIe 4.0 x16 link width at the card's upstream port (16.0 GT/s x16; the GPU function behind the card's own switch reports 2.5 GT/s x1, normal for DG2; read 2026-12-26)                                                      |
| Host                 | AMD Ryzen 9 3900X 12-Core Processor, 24 threads (`lscpu`); CPU governor `performance`; 24 GiB RAM, 512 MiB swap (`free -h`) given to a Linux container; memory type, configured speed and channel count not recorded                                                                                                                                 |
| Driver               | Mesa ANV 26.3.3 (`vulkan-intel 1:26.3.3-1`, `pacman -Q`; `INTEL_OPEN_SOURCE_MESA`, `driverVersion 0x6803003`, i915; `infr tune show --json`, cross-checked with `vulkaninfo`); Vulkan loader 1.4.370 (`vulkan-icd-loader 1.4.370.0-1`)                                                                                                               |
| OS                   | Arch Linux (rolling), kernel 7.0.14 (`uname -r`), i915, Linux container                                                                                                                                                                                                                                                                              |
| Owner                | the Arc A750 box                                                                                                                                                                                                                                                                                                                                     |
| Last full sweep      | 2026-12-26 partial: prefill with the three Xe1 gemm rows active and `tg64` at four depths at `58d5205a` (release build from `cargo build --release --locked -p infr-cli`, rustc 1.101.0, shaderc 2026.5), llama.cpp `5090ef2882aa8c665218b633b840ef48afd186c0` (CMake Release, `GGML_VULKAN=ON`, `GGML_NATIVE=ON`, gcc 16.2.1, tree clean); see Runs |

## Lagging (infr/llama < 1.0)

| Model         | Quant  | Shape      | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | ---------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | pp512@d0   | 5,580    | 7,768         | 0.718      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp2048@d0  | 5,414    | 6,002         | 0.902      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d16k | 808      | 922           | 0.877      | 1   |
| Qwen3-0.6B    | Q4_K_M | pp512@d32k | 372      | 492           | 0.756      | 1   |
| Qwen3-0.6B    | Q4_K_M | tg64@d16k  | 59.6     | 71.4          | 0.835      | 2   |
| Qwen3-0.6B    | Q4_K_M | tg64@d32k  | 33.4     | 45.6          | 0.733      | 2   |
| Qwen3-1.7B    | Q4_K_M | pp512@d0   | 2,474    | 3,675         | 0.673      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp2048@d0  | 2,425    | 3,265         | 0.743      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d16k | 669      | 793           | 0.844      | 1   |
| Qwen3-1.7B    | Q4_K_M | pp512@d32k | 356      | 457           | 0.779      | 1   |
| Qwen3-1.7B    | Q4_K_M | tg64@d0    | 121      | 145           | 0.832      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d4k   | 89.0     | 112           | 0.794      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d16k  | 49.0     | 66.0          | 0.743      | 2   |
| Qwen3-1.7B    | Q4_K_M | tg64@d32k  | 30.1     | 43.2          | 0.697      | 2   |
| gemma-3-1b-it | Q4_K_M | pp512@d0   | 4,110    | 5,100         | 0.806      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d16k | 2,253    | 2,814         | 0.801      | 1   |
| gemma-3-1b-it | Q4_K_M | pp512@d32k | 1,583    | 1,998         | 0.792      | 1   |

## Winning (infr/llama >= 1.0)

| Model         | Quant  | Shape     | infr t/s | llama.cpp t/s | infr/llama | Run |
| ------------- | ------ | --------- | -------- | ------------- | ---------- | --- |
| Qwen3-0.6B    | Q4_K_M | tg64@d0   | 210      | 175           | 1.202      | 2   |
| Qwen3-0.6B    | Q4_K_M | tg64@d4k  | 129      | 129           | 1.003      | 2   |
| gemma-3-1b-it | Q4_K_M | pp2048@d0 | 5,098    | 4,623         | 1.103      | 1   |
| gemma-3-1b-it | Q4_K_M | tg64@d0   | 156      | 116           | 1.338      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d4k  | 131      | 114           | 1.146      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d16k | 112      | 108           | 1.038      | 2   |
| gemma-3-1b-it | Q4_K_M | tg64@d32k | 106      | 97.0          | 1.089      | 2   |

How to reproduce a sweep, and the methodology a comparison has to respect, is
[`../results.md`](../results.md); the prefill-at-depth analysis is
[`../vulkan-long-context.md`](../vulkan-long-context.md), and the decode
analysis is [`../vulkan-decode.md`](../vulkan-decode.md).

### Runs

- **Run 1 — 2026-12-26, Qwen3-0.6B, Qwen3-1.7B and gemma-3-1b-it `Q4_K_M`;
  prefill with `gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=true`.**
  - infr: release build at `58d5205a` (`cargo build --release --locked -p infr-cli`,
    rustc 1.101.0, shaderc 2026.5), default config, f16 KV, default
    llama-bench workload; the prefill parameter sets, in the order run
    (A B C D E, then reversed), were: A
    `INFR_TUNE=gemm.dp4a_kq=true,gemm.mmq_wide=off,gemm.mmq_lo=false` (the
    previous defaults with the rows off); B
    `INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=off,gemm.mmq_lo=false`; C B plus
    `gemm.mmq_wide=128x64`; D the default config on `58d5205a`, which selects
    the three shipped rows
    (`gemm.dp4a_kq=false,gemm.mmq_wide=128x64,gemm.mmq_lo=true`); and E
    `INFR_TUNE=gemm.dp4a_kq=false,gemm.mmq_wide=off,gemm.mmq_lo=true`.
  - llama.cpp: `5090ef2882aa8c665218b633b840ef48afd186c0`, CMake Release,
    `GGML_VULKAN=ON`, `GGML_NATIVE=ON`, gcc 16.2.1, tree clean
    (`ref/llama.cpp/build/bin/llama-bench`), flags
    `-ngl 999 -dev Vulkan0 -fa auto -o json`, same cells; before and after the
    infr runs of each cell.
  - Driver and device: Mesa ANV 26.3.3 (`INTEL_OPEN_SOURCE_MESA`,
    `driverVersion 0x6803003`, `vulkan-intel 1:26.3.3-1`), i915, kernel 7.0.14,
    `Vulkan0` (Arc A750).
  - Models: `unsloth/Qwen3-0.6B-GGUF` revision
    `50968a4468ef4233ed78cd7c3de230dd1d61a56b`, `Qwen3-0.6B-Q4_K_M.gguf`, sha256
    `ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a`;
    `unsloth/Qwen3-1.7B-GGUF` revision
    `d7f544eead698dbd1f15126ef60b45a1e1933222`, `Qwen3-1.7B-Q4_K_M.gguf`, sha256
    `b139949c5bd74937ad8ed8c8cf3d9ffb1e99c866c823204dc42c0d91fa181897`;
    `unsloth/gemma-3-1b-it-GGUF` revision
    `f0b45be0aac41bd6a100a4b5734cad5f67255bfb`, `gemma-3-1b-it-Q4_K_M.gguf`,
    sha256
    `8270790f3ab69fdfe860b7b64008d9a19986d8df7e407bb018184caa08798ebd`.
  - Commands:
    `INFR_DEV=Vulkan0 INFR_TUNE=<arm> infr bench unsloth/<model>-GGUF:Q4_K_M --dev Vulkan0 -p P -n 0 -d D -r R --json` (no `INFR_TUNE` for arm D) and
    `llama-bench -m <file>.gguf -dev Vulkan0 -ngl 999 -fa auto -p P -n N -d D -r R -o json`
    with `<file>.gguf` = `Qwen3-0.6B-Q4_K_M.gguf`, `Qwen3-1.7B-Q4_K_M.gguf` or
    `gemma-3-1b-it-Q4_K_M.gguf`.
    All four prefill cells ran the ten infr runs in order A B C D E E D C B A
    (two runs each arm) at `-r 9` for `pp512@d0`, `-r 6` for `pp2048@d0`,
    `-r 4` for `pp512@d16k` and `-r 3` for `pp512@d32k`; llama.cpp ran before
    and after at the same `-r`. Each cell was preceded by a discarded `-r 1`
    run of arms A and D. Both tools ran one repetition more than counted and
    the first repetition of each run is dropped in the means.
  - Ubatch: infr 1024 rows; llama-bench its 512-row default (neither tool's
    flags override it). Load: three `gatr perf` locks, one per model (each
    also running the Run 2 cells): Qwen3-0.6B 2026-12-26 08:58:09–09:19:46
    UTC; Qwen3-1.7B 2026-12-26 09:36:39–10:03:43 UTC; gemma-3-1b-it 2026-12-26
    10:27:55–10:47:43 UTC; 1-minute load 0.46 to 2.07 across the runs. The
    repeated cells ran under Qwen3-0.6B 2026-12-26 11:55:53–11:59:52 UTC;
    Qwen3-1.7B 2026-12-26 12:00:32–12:05:06 UTC; 1-minute load 0.55 to 1.70.
  - Ratios are quotients of the unrounded means of the kept repetitions (`avg`
    in the raw block); the table's t/s are rounded per the table layout (one
    decimal below 100, whole numbers at or above 100).
  - Not run: `Qwen3-8B` `Q4_K_M`, `Qwen3-30B-A3B` `Q4_K_M`,
    `ERNIE-4.5-0.3B-PT` `F16` and the `Ternary-Bonsai` models every required
    shape (time: the partial baseline covered three models); `Qwen3-0.6B`,
    `Qwen3-1.7B` and `gemma-3-1b-it` `Q4_K_M` every required shape not listed
    above (`pp2`/`pp4`/`pp8`/`pp16` at d0 and depths, `pp8k`/`pp16k`/`pp32k@d0`,
    `tg128@d0`, `tg256@dD`, `pg...`: time; 64k: context).
- **Run 2 — 2026-12-26, `tg64@d0`, `tg64@d4k`, `tg64@d16k` and `tg64@d32k` at
  default tuning on `58d5205a` (which selects the three rows), Qwen3-0.6B,
  Qwen3-1.7B and gemma-3-1b-it `Q4_K_M`.**
  - infr: release build at `58d5205a`, default tuning, f16 KV, default
    llama-bench workload, `infr bench <model> --dev Vulkan0 -p 0 -n 64 -d D -r R --json`,
    two runs at each depth (`-r 6` at d0 and d4k, `-r 4` at d16k and d32k); the
    first repetition of each run is dropped in its mean; `tg64` with the three
    gemm rows off was not measured.
  - `58d5205a` selects the three gemm rows; `33035fed` adds
    `intel-xe1-discrete-decode-short-pipeline` (turning
    `attn_decode.short_pipeline = hd128` on for discrete Xe1), so the current
    default resolves four rows on this card and these `tg64` figures predate
    that row.
  - llama.cpp: the `5090ef2882aa8c665218b633b840ef48afd186c0` Release
    `llama-bench` values from Run 1, same cells, before and after the two infr
    runs at each depth and at the same `-r`; the first repetition is dropped in
    the mean.
  - Driver and device: Mesa ANV 26.3.3, i915, kernel 7.0.14, `Vulkan0` (Arc
    A750). The same three `gatr perf` locks as Run 1, one per model:
    Qwen3-0.6B 2026-12-26 08:58:09–09:19:46 UTC; Qwen3-1.7B 2026-12-26
    09:36:39–10:03:43 UTC; gemma-3-1b-it 2026-12-26 10:27:55–10:47:43 UTC;
    1-minute load 0.46 to 2.07 across the runs. The repeated cells ran under
    Qwen3-0.6B 2026-12-26 11:55:53–11:59:52 UTC; Qwen3-1.7B 2026-12-26
    12:00:32–12:05:06 UTC; 1-minute load 0.55 to 1.70.
  - Ubatch: infr 1024 rows; llama-bench 512 rows. Ratios are quotients of the
    unrounded means of the kept repetitions; t/s are rounded per the table
    layout.
  - Not run: `tg128@d0`, `tg256@d16k`, `tg256@d32k` and `tg64@d8k` (time),
    `tg64@d64k` (context), and `tg64` with the three gemm rows off.

- **Repeated cells:** Two cells were measured again whole-cell, both tools and
  all arms, because their two rounds were more than 3% apart: Qwen3-0.6B
  `tg64@d32768` and Qwen3-1.7B `pp512@d16384`; the first values are in the raw
  block. Qwen3-1.7B `pp512@d16384` was measured twice because its rounds were
  more than 3% apart; they still are in the repeat (3.1% for llama.cpp, 3.2% for
  the arm with one code). D over llama.cpp is 0.837x in the first measurement
  and 0.844x in the repeat. Its ratios carry that uncertainty; both measurements
  are in the raw block.
