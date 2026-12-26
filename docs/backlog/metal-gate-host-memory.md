# The Metal tolerance gate skips on an 18 GB Mac that has the room

2026-12-27.

`hostroom::host_room` lets a unified-memory device load a model when the load
and a quarter of the host's memory are available. On an 18 GB Mac that quarter
is 4.8 GB, and macOS often reports less than that plus the model.

**Evidence:** on an Apple M3 Pro with 18 GB, macOS 26.7.1, with other sessions
open, `infr_plat::mem::available` gave 4.6 GB, so the gate refused Qwen3-0.6B
(it asks for 5.6 GB) and Qwen3.5-0.8B (5.9 GB). Minutes before,
`measure_metal_tolerance`, which does not ask on short prompts, had run
Qwen3.5-0.8B on the same Mac.

**What is open:** which half is too strict.

- The figure. On macOS it is free less speculative, plus inactive and purgeable
  pages. It leaves out active pages, and with them any file cache macOS counts
  as active, which can be reclaimed without swapping.
- The margin. A quarter was chosen for a 16 GB host whose integrated GPU ran
  next to a desktop, not for a Mac.

**What would settle it:** on a Mac reporting under 6 GB, run
`metal_seam_tolerance_qwen3` with the check off and log, once a second, the
probe's figure, the swap in use and the system's own free percentage
(`memory_pressure`). If the swap does not grow, the probe or the margin can give
way; the rule is shared with the integrated GPUs of other hosts, so it changes
for all of them or gets a macOS figure of its own.
