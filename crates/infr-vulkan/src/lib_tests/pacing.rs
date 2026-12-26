//! When a forward is cut into submissions.

use super::*;

/// `device.submit_dispatches` (`INFR_SUBMIT_DISPATCHES`) overrides the measured initial submit
/// cap, `0` meaning "never split"; unset keeps `initial_submit_dispatch_cap(integrated, slow)`.
/// A configured 0 is also a kill switch: a forward that would arm the splitter does not.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_zero_is_never_armed() {
    let mut cfg = test_config();
    cfg.device.submit_dispatches = Some(0);
    let be = VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with");
    be.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 750);
    assert_eq!(
        be.submit_dispatch_cap(),
        0,
        "INFR_SUBMIT_DISPATCHES=0 re-armed"
    );
}

/// The arming rule over GPU-busy time: a never-split device arms only past the danger
/// threshold, a splitting device only tightens, and the kill switch wins over both.
#[test]
fn only_the_derived_slow_class_seed_spares_decode() {
    // The slow-class seed: prefill only.
    assert!(prefill_only_seed(None, true, false, true, 64));
    // A cap set by tuning (row, file, user) or `device.submit_dispatches` applies everywhere.
    assert!(!prefill_only_seed(None, false, false, true, 16));
    assert!(!prefill_only_seed(Some(64), true, false, true, 64));
    // Integrated devices, fast devices and a cap of 0 (no split) never take the exemption.
    assert!(!prefill_only_seed(None, true, true, true, 128));
    assert!(!prefill_only_seed(None, true, false, false, 64));
    assert!(!prefill_only_seed(None, true, false, true, 0));
}

/// How decode is submitted on every class of device, before and after a prefill armed the
/// splitter, and after each run of decode samples.
#[test]
fn decode_runs_whole_only_where_it_is_paced_and_measured_fast() {
    use DecodePace::{Fast, Slow, Unjudged};
    // Every sample here is of one step, and the next step reaches as far.
    const AT: usize = 5_000;
    const WHOLE: (usize, usize) = (0, usize::MAX);
    let half = infr_core::SUBMIT_DANGER_NS / 2;
    // (class, `device.submit_dispatches`, derived cap, integrated, slow class,
    //  the cap at the start, the cap after a measured prefill)
    let paced = [
        ("discrete", None, true, false, false, 0, 62),
        ("slow-class discrete", None, true, false, true, 64, 16),
    ];
    let split = [
        ("integrated", None, true, true, false, 128, 50),
        ("a person's cap", Some(32), true, false, false, 32, 16),
        (
            "a person's cap, slow class",
            Some(32),
            true,
            false,
            true,
            32,
            16,
        ),
        ("a tuning row's cap", None, false, false, false, 16, 16),
    ];
    let state =
        |(_, set, derived, integrated, slow, cap, _): (_, _, _, _, _, usize, usize)| DecodePacing {
            submit_cap: cap,
            prefill_only: prefill_only_seed(set, derived, integrated, slow, cap),
            paced: decode_is_paced(set, derived, integrated),
            pace: Unjudged,
        };
    let armed = |s: DecodePacing, cap| DecodePacing {
        submit_cap: cap,
        prefill_only: false,
        ..s
    };
    let after = |s: DecodePacing, ns: &[u64]| DecodePacing {
        pace: ns
            .iter()
            .fold(s.pace, |p, &ns| p.max(DecodePace::of(ns, AT))),
        ..s
    };
    let how = |s: DecodePacing| (s.cap(AT), s.max_chain());
    for row in paced {
        let (start, cap) = (state(row), row.6);
        assert_eq!(how(start), WHOLE, "{}: nothing measured", row.0);
        assert!(!start.watched(), "{}: a clock before the cap armed", row.0);
        let s = armed(start, cap);
        for (samples, pace, want) in [
            (&[][..], Unjudged, cap),
            (&[half - 1], Fast(AT), 0),
            (&[half], Slow, cap),
            (&[1, half - 1, 1], Fast(AT), 0),
            (&[1, half], Slow, cap),
            (&[1, half, 1, 1], Slow, cap),
        ] {
            let s = after(s, samples);
            assert_eq!(s.pace, pace, "{} {samples:?}", row.0);
            assert_eq!(how(s), (want, 1), "{} {samples:?}", row.0);
            assert_eq!(s.watched(), pace != Slow, "{} {samples:?}", row.0);
        }
    }
    for row in split {
        let start = state(row);
        for (s, cap) in [(start, row.5), (armed(start, row.6), row.6)] {
            assert!(!s.watched(), "{}", row.0);
            // A pace there would change nothing either.
            for s in [s, after(s, &[1])] {
                assert_eq!(how(s), (cap, 1), "{}", row.0);
            }
        }
    }
    // The kill switch: never armed, so never split, never bounded and never timed.
    let off = state(("off", Some(0), true, false, false, 0, 0));
    assert_eq!(how(off), WHOLE);
    assert!(!off.watched());
}

/// A fast step vouches for decode up to twice its reach, a further one for more, and a slow one
/// ends it at every reach.
#[test]
fn a_fast_decode_vouches_for_twice_its_reach() {
    use DecodePace::{Fast, Slow, Unjudged};
    const CAP: usize = 16;
    let half = infr_core::SUBMIT_DANGER_NS / 2;
    let cap = |pace: DecodePace, reach| {
        DecodePacing {
            submit_cap: CAP,
            prefill_only: false,
            paced: true,
            pace,
        }
        .cap(reach)
    };
    // One layer at depth 1,000 vouches for depth 2 * 1,000 + 512 and no further.
    let near = DecodePace::of(half - 1, decode_reach(1, 1_000));
    assert_eq!(cap(near, decode_reach(1, 0)), 0);
    assert_eq!(cap(near, decode_reach(1, 2_512)), 0);
    assert_eq!(cap(near, decode_reach(1, 2_513)), CAP);
    // A step from an empty cache already covers a short prompt.
    let start = DecodePace::of(1, decode_reach(28, 0));
    assert_eq!(cap(start, decode_reach(28, 512)), 0);
    assert_eq!(cap(start, decode_reach(28, 513)), CAP);
    // A one-layer draft head says nothing about the 28 layers at the same depth.
    let draft = DecodePace::of(1, decode_reach(1, 100_000));
    assert_eq!(cap(draft, decode_reach(1, 100_000)), 0);
    assert_eq!(cap(draft, decode_reach(28, 100_000)), CAP);
    // A graph without a layer still counts as one.
    assert_eq!(decode_reach(0, 7), decode_reach(1, 7));

    let far = DecodePace::of(1, decode_reach(1, 40_000));
    for (a, b, most) in [
        (Unjudged, near, near),
        (near, far, far),
        (far, near, far),
        (far, Slow, Slow),
        (Slow, far, Slow),
    ] {
        assert_eq!(a.max(b), most);
        // The atomic keeps the maximum of the integers, so they have to order alike.
        assert_eq!(
            DecodePace::from_bits(a.to_bits().max(b.to_bits())),
            most,
            "{a:?} {b:?}"
        );
    }
    assert_eq!(cap(DecodePace::of(half, decode_reach(1, 1)), 0), CAP);
    // No reach is taken for one of the two ends.
    for reach in [0, usize::MAX] {
        assert!(matches!(
            DecodePace::from_bits(Fast(reach).to_bits()),
            Fast(_)
        ));
    }
}

#[test]
fn next_submit_cap_arms_only_on_long_gpu_forwards() {
    let danger = infr_core::SUBMIT_DANGER_NS;
    // A healthy discrete forward stays unsplit.
    assert_eq!(next_submit_cap(0, 40_000_000, 750, false), 0);
    // A forward that kept the GPU busy past the threshold arms, at the measured cap.
    let armed = next_submit_cap(0, 3 * danger, 750, false);
    assert_eq!(
        armed,
        infr_core::submit_cap_from_measurement(3 * danger, 750)
    );
    assert!(armed > 0 && armed < 750, "armed cap {armed}");
    // An armed device never loosens on a fast sample, and tightens on a slower one.
    assert_eq!(next_submit_cap(armed, 1_000_000, 750, false), armed);
    assert!(next_submit_cap(armed, 30 * danger, 750, false) < armed);
    // The kill switch.
    assert_eq!(next_submit_cap(0, 3 * danger, 750, true), 0);
}

/// The splitter judges a forward by its GPU time: host time inside the forward — what a paged
/// model's cold page-in is — must not arm it. One "forward" of two segments with a host sleep
/// past the danger threshold between them, judged through the same `ForwardClock` that
/// `execute_static` uses; the cap must be exactly what it was (0 on a discrete GPU, the seeded
/// integrated cap otherwise). Judged by wall time instead, this arms (discrete) or tightens to
/// the 16-dispatch floor (integrated).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn host_time_in_a_forward_does_not_arm_the_splitter() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let before = be.submit_dispatch_cap();
    let buf = be.alloc(1 << 20, BufferUsage::Activations).unwrap();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    rec.zero(buf.as_ref(), 1 << 18);
    let seg = rec.finish_nowait().unwrap();
    std::thread::sleep(std::time::Duration::from_nanos(
        infr_core::SUBMIT_DANGER_NS + 200_000_000,
    ));
    seg.wait().unwrap();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    rec.zero(buf.as_ref(), 1 << 18);
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    assert!(
        busy < infr_core::SUBMIT_DANGER_NS / 10,
        "judged {busy} ns for two tiny segments"
    );
    clock.observe(&be, 2, None);
    assert_eq!(
        be.submit_dispatch_cap(),
        before,
        "host time in the forward moved the submit cap"
    );
}

/// The segment clock measures GPU work: a forward of real dispatches reports a non-zero GPU
/// time no larger than its wall time (on a device whose queue writes timestamps — every device
/// this runs on; an untimed device would fall back to wall time, which this also bounds).
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn forward_clock_measures_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let clock = be.forward_clock();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    rec.finish().unwrap();
    let busy = clock.busy_ns(&be);
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(busy > 0, "no GPU time measured");
    assert!(
        busy <= wall_ns,
        "GPU time {busy} ns exceeds wall {wall_ns} ns"
    );
}

/// `finish_timed` and `wait_timed` hand back the closing segment's GPU time on a queue that
/// writes timestamps (every device this runs on). The `None` arm (a queue family with no
/// timestamp bits) cannot be forced: `segment_ts_period` is fixed at device creation.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn finish_timed_returns_the_segments_gpu_time() {
    let be = VulkanBackend::new_with(Arc::new(test_config())).expect("VulkanBackend::new_with");
    assert!(
        be.shared.segment_ts_period.is_some(),
        "this device's queue writes no timestamps"
    );
    let buf = be.alloc(64 << 20, BufferUsage::Activations).unwrap();
    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "finish_timed gave {ns:?} against {wall_ns} ns of wall time"
    );

    let wall = std::time::Instant::now();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    for _ in 0..8 {
        rec.zero(buf.as_ref(), 16 << 20);
    }
    let ns = rec.finish_nowait().unwrap().wait_timed().unwrap();
    let wall_ns = wall.elapsed().as_nanos() as u64;
    assert!(
        ns.is_some_and(|t| t > 0 && t <= wall_ns),
        "wait_timed gave {ns:?} against {wall_ns} ns of wall time"
    );
}

#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn config_submit_dispatches_overrides_the_splitter_cap() {
    let build = |n: Option<usize>| {
        let mut cfg = test_config();
        cfg.device.submit_dispatches = n;
        VulkanBackend::new_with(Arc::new(cfg)).expect("VulkanBackend::new_with")
    };
    let dflt = build(None);
    let integrated = dflt.caps().integrated;
    assert_eq!(
        dflt.submit_dispatch_cap(),
        infr_core::initial_submit_dispatch_cap(integrated, dflt.shared.slow_device)
    );
    drop(dflt);
    assert_eq!(build(Some(7)).submit_dispatch_cap(), 7);
    assert_eq!(build(Some(0)).submit_dispatch_cap(), 0, "0 = no split");
}
