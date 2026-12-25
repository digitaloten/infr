# On the Xe1 a `native_mmv_mrow` pin fixes the 8-row verify mismatch and over-pins the `_m16` rows

2026-12-25.

**Tag:** vulkan · accuracy · intel · **Waits for:** a run on the AMD devices and
a decision on the `_m16` pin

`packed_metadata_matches_scalar_exact` (`tests/mmv_q4k_meta.rs`) failed on the
Xe1 (ANV): with `mmv_o4` off and `mmv_m4` on, row 0 of 5 or 8 rows
(`native_mmv_mrow_q4k`) differed in the last bit from the same row in a run of up
to 4 (`_m4`); the MX550 passed. The cause was the unpinned width:
`linear_mmv_mrow_rows_at` and `linear_mmv_mrow_fuseq_at` let the driver pick the
width, and ANV compiled the 8-row build at SIMD8 while `_m4` stayed at SIMD16.

That is fixed in code by `30fb72b0`: both call sites in
`crates/infr-vulkan/src/recorder/linear_mmv.rs` now use
`be.kernel_sg(..., self.sgp())`, so decode, verify and fused-residual builds of
`native_mmv_mrow.comp` compile at one width. `packed_metadata_matches_scalar_exact`
should now pass on the Xe1; the run is still owed.

The same pin covers the `_m16` builds (rows 9 to 16). The earlier measurement on
this item put pinning `_m16` at 20 to 29% slower on the Xe1, and on the A750 every
`_m16` build spills at SIMD16 (31:50 to 62:66 under `INTEL_DEBUG=cs`). At up to
8 rows the pin's cost was measured (Q4_K, 1536 and 2048 wide, 1024 outputs, two
runs under `gatr perf`): the Xe1 8-row two-output build -3% to +18% time, all
others level; MX550 level. An integrated GPU does not take that build by
default. Open:

- Decide whether `_m16` keeps the shared pin (one width for every build), leaves
  the driver's width for rows above 8, or pins SIMD8 on the Xe1.
- Check the 8- and 16-row builds of the other formats, the fused-quant call
  site, AMD devices (where the pin may change the width and so the sums that
  `int8_mmv_reproduces_its_order_bit_for_bit` measures), and an Arc card, which
  takes the two-output builds by default from 2048 wide.

The exact bits are the test's claim, because verify must pick the token decode
would: don't loosen it. `linear_mmv_mrow_rows_at` and
`linear_mmv_mrow_fuseq_at` are the two sites.
