# The recorder tests are not clean under synchronization validation

2026-12-26.

**Tag:** Vulkan · recorder tests · **Blocked on:** nothing

The run in `docs/perf/benchmarking.md` ("Validating Vulkan work") reports nothing
about a read that is not ordered after its write, but it is not silent. On an
Intel Arc A750 (Mesa ANV 26.3.3), over the GPU tests under `recorder::`:

- `a_failed_recording_is_not_submitted_by_a_work_cut`: 223 write-after-write
  reports between the ranges of one dispatch that the work splitter cut
  (`vkCmdDispatchBase`). The ranges write different rows; the layer goes by the
  whole buffer. Not a fault as far as read, but not proven either.
- `a_recording_after_warm_up_creates_no_command_pool` (102),
  `every_way_a_recording_ends_gives_its_buffer_back`,
  `several_segments_in_flight_have_buffers_of_their_own` and
  `two_threads_record_and_submit_on_one_backend`: one buffer filled again by a
  later submission with no barrier between the two. The last one fails under the
  layer, because it asserts an empty log.
- `exl3_default_wrappers_read_their_own_tuning`,
  `embed_gather_refuses_a_forced_fold_on_an_unaligned_row`,
  `a_recorder_dropped_without_finishing_gives_its_buffer_back`,
  `a_segment_dropped_under_a_queue_hold_is_leaked` and the two
  `moe_topk_refuses_*` tests: objects still alive when the device goes, a query
  pool in the one read. A `Recorder` has no `Drop`, so a test that drops one
  leaves them.

To do: give the fill tests a `seed_barrier` in the continuing recording, or a
buffer each; have the refusal tests discard their recorder; then the run can be
held to an empty log, which is what would make it usable as a check.
