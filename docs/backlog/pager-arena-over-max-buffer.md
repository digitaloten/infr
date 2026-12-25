# A pager arena can exceed `maxBufferSize`

2026-12-25.

**Kind:** memory-safety limits · **Blocked on:** nothing; the owner chose the
direction on 2026-12-25

`GpuPager::new` (`crates/infr-vulkan/src/pager.rs`) creates one device buffer of
`n_slots * slot_bytes`. `validate_pager_dims` checks zero, alignment and
overflow only, while `moe_pool_slots` and `dense_stream_pool_slots` bound that
product by the VRAM budget, not by `max_buffer_size()`. On the Arc A750 (Mesa
ANV 26.3.3, i915) `maxBufferSize` is 4 GiB, so a streamed model with most of its
blocks in one pool can get an arena up to the whole budget, above the Vulkan
limit. Mesa 26.3.3's `anv_CreateBuffer` accepts it today (it refuses only sizes
above the GPU address space), and weight slot addresses are computed in 64 bits,
so no wrong output is expected now; it is still invalid Vulkan. Other backends
are not affected: the A750 reports this limit and 64-bit addressing.

The owner decided (2026-12-25) not to clamp the arena to `maxBufferSize`,
because clamping one pool would cut a streamed model's block cache on an 8 GiB
card from about 7 to 4 GiB. The fix is to split one pool over several buffers,
or import with a larger limit where the driver allows it. Until one of those
lands, the single-buffer arena stays; its host test should pin the split
capacity (300 MiB slots, a 6 GiB budget and a 4 GiB limit give 13 slots; with
no limit, 20).
