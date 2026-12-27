# A recorded decode replay keeps its segmentation after the dispatch cap ratchets

2026-12-08, cut down 2026-12-28.

**Tag:** vulkan · dispatch · **Kind:** defect · **Severity:** medium

Only where decode shares prefill's cap: integrated devices, and any device with
a configured or tuned cap. There a decode replay (`record_decode_replay`) fixes
its segmentation at record time and its time is not measured. When the cap later
ratchets down (`next_submit_cap`), the recording keeps the old cut points, so a
recorded step keeps whatever time bound it was cut to. A device whose decode has
a cap of its own times its replays and records again (`observe_replay`,
`must_recut`); extending that to these devices is what is open.

- **Evidence:** verified by reading; not run.
- **Proposed test (not written):** on a backend with
  `device.submit_dispatches = 64`, record a replay, feed `observe_forward` a
  slow sample, assert the next replay is cut again.
