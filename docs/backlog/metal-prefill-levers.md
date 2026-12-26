# Metal's prefill levers, in order, once a Mac can measure them

2026-12-12.

**Blocked on** a Mac. On 2026-12-27 `pp512` ran at 0.90 to 0.94x of llama.cpp's
Metal backend at d0, but at 0.56 to 0.76x at 16k, and `pp4` at 0.24 to 0.66x
there ([`m3pro-metal.md`](../perf/devices/m3pro-metal.md)), so attention over a
deep cache comes before the levers below, which are about the shallow band. In
July that band sat at a tile floor of about 53% of the f16 `simdgroup_matrix`
peak (`docs/backends/metal.md`, "Numbers" and "Remaining levers").

1. **The GEMM tile.** Profile the `linear_*_cmm` and `_hmm` GEMMs with Xcode's
   per-line shader profiler, against llama.cpp's `mul_mm` kernels.
2. **An int8 path.** Metal reports `i8_dot: false` and `coopmat_i8: None`, so
   every quantized GEMV and GEMM runs float, where Vulkan's int8 families carry
   much of its speed. First question: does Apple hardware have an instruction
   that makes quantized activations pay? Read what
   `ref/llama.cpp/ggml/src/ggml-metal` does. The float path may win; measure
   before building.
3. **Metal 4 tensor operations.** Likely M5 only (`has tensor = false` on M3). A
   capability-gated path chosen in `policy.rs`, with the `simdgroup_matrix` GEMM
   as the fallback.
