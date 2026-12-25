# On i915 without CAP_PERFMON the live VRAM budget ignores other processes

2026-12-25.

**Kind:** findings/build flags · **Blocked on:** an owner decision on
`CAP_PERFMON`, if anything

On the Arc A750 (i915, Mesa ANV 26.3.3) `VK_EXT_memory_budget`'s free figure
does not account for other processes. `i915_query.c` returns
`unallocated_size = probed_size` without `CAP_PERFMON`; Mesa's i915
`intel_device_info.c` takes that as the free size and `anv_get_memory_budget`
computes `budget = min(heap, own usage + 0.9 * free)`. With a heap of 8128 MiB
`free` is `min(7315, 8128 - own usage)` MiB whatever anyone else holds.
`vram_info_with_limit`'s comment assumes the driver's figure counts other
processes; on this card it does not. Another process's memory is therefore not
counted by the context fit, the KV placement or the guard, and this process's
first roughly 813 MiB do not lower the free figure either, so the guard's real
limit is the heap less its 256 MiB headroom (7872 MiB), not the driver's 90%.

This was read from the driver and kernel source, not tested with two live
processes. The cheap check is: process A holds 2 GiB written, process B reads
`infr tune show`; expect no change in `available` (UNVERIFIED, as is what the
card does when over-committed).

No unprivileged Vulkan figure fixes this; `probe_budget_ceiling` does not run on
a discrete ANV device (`budget_probe_applies` requires unified memory) and is
not recommended. The smallest fix is to say so once at startup when `live` is
set on a discrete i915 ANV device, pointing to `device.max_vram`, and to correct
the comment in `vram_info_with_limit` and `docs/backlog/anv-uma-budget-guard.md`.
Granting `CAP_PERFMON` to the binary makes the figure honest, but that is the
owner's choice. The host test is to feed `vram_info_from` two snapshots built
with the ANV formula, one with and one without 4 GiB held elsewhere, and pin
that they are equal as the documented limit.
