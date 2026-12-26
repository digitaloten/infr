# `observe_forward` ratchets the submit cap with a separate load and store

2026-12-26.

`VulkanBackend::observe_forward` loads `submit_dispatch_cap`, computes the next
cap with `next_submit_cap` and stores it. Two threads that end a forward on one
backend at the same time can both load the old cap, and the later store wins
also where it is the looser one: one computes 300 and the other 40, and the cap
ends at 300 though it is meant only to tighten. The next slow forward tightens
it again. Two threads can also both log that the splitter armed.

- **Evidence:** read in the code, not run.
- **What it would take:** `AtomicUsize::fetch_update` over the same pure rule,
  so that a store happens only where it arms or tightens, and the log line only
  for the thread that armed it. `VulkanShared::decode_took` already moves its
  own state with an atomic maximum.
