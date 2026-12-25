# The recorder tests are not clean under synchronization validation

2026-12-26.

**Tag:** Vulkan · recorder tests · **Blocked on:** nothing

The synchronization-validation run in `docs/perf/benchmarking.md` ("Validating
Vulkan work") reports nothing about a read that is not ordered after its write,
but the recorder tests are not silent under it. The reports and counts on the
parent after `a2a6e871c` are being measured again and are added here with the
run.

To do: give the fill tests a `seed_barrier` in the continuing recording, or a
buffer each; have the refusal tests discard their recorder; then the run can be
held to an empty log, which is what would make it usable as a check.
