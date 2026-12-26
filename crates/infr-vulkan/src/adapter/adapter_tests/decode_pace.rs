//! Decode after a prefill armed the submit splitter: split until a decode step is measured fast,
//! whole while it stays fast and near, and split for good after a slow one.

use super::replay::{RopeAttention, rope_attention};
use super::*;

const N_HEAD: usize = 2;
const HEAD_DIM: usize = 128;
/// Rows of the KV cache, so the positions a tape may reach.
const ROWS: usize = 2048;
/// Further than a fast step at a position under 100 vouches for.
const FAR: usize = 1500;
const FAST_NS: u64 = infr_core::SUBMIT_DANGER_NS / 2 - 1;
const SLOW_NS: u64 = infr_core::SUBMIT_DANGER_NS / 2;

/// A backend whose decode is paced, or `None` with the reason reported. `replay` off takes the
/// static path.
fn paced_backend(test: &str, replay: bool) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.replay = replay;
    cfg.kernels.vulkan.gpu_pos = true;
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    if !be_.shared.decode_paced || be_.submit_dispatch_cap() != 0 {
        infr_testkit::not_exercised(test, "an integrated or slow-class device, or a set cap");
        return None;
    }
    Some(be_)
}

/// Run `f` with every measured decode time replaced by `ns`.
fn timed<R>(ns: u64, f: impl FnOnce() -> R) -> R {
    crate::pacing::TEST_DECODE_NS.set(Some(ns));
    let r = f();
    crate::pacing::TEST_DECODE_NS.set(None);
    r
}

/// A one-row decode of `extra` more dispatches than an attention needs, over buffers of its own,
/// with a sampled id at its end, so that it can chain.
struct Decode<'a> {
    be_: &'a VulkanBackend,
    plan: Box<dyn Plan>,
    ids: Vec<TensorId>,
    bufs: Vec<Box<dyn Buffer>>,
}

impl<'a> Decode<'a> {
    fn new(be_: &'a VulkanBackend, extra: usize) -> Self {
        let n = N_HEAD * HEAD_DIM;
        let RopeAttention {
            mut g,
            x,
            qw,
            pos,
            kc,
            vc,
            dst,
        } = rope_attention(N_HEAD, 1, HEAD_DIM, ROWS);
        for _ in 0..extra {
            g.push(Op::Softcap {
                x: dst,
                dst,
                cap: 1.0,
                n: n as u32,
            });
        }
        let id = g.output(TensorDesc::new(vec![1], DType::I32));
        g.push(Op::Argmax {
            x: dst,
            dst: id,
            n: n as u32,
            rows: 1,
        });
        let f32s = |n: usize, salt: usize| -> Vec<f32> {
            (0..n)
                .map(|i| ((i * 7 + salt) % 13) as f32 * 0.1 - 0.6)
                .collect()
        };
        let f16s = |salt| -> Vec<u8> {
            f32s(ROWS * HEAD_DIM, salt)
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                .collect()
        };
        let buf = |bytes: &[u8], usage| {
            let b = be_.alloc(bytes.len(), usage).unwrap();
            be_.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let act = BufferUsage::Activations;
        let bufs = vec![
            buf(bytemuck::cast_slice(&f32s(n, 1)), act),
            buf(bytemuck::cast_slice(&f32s(HEAD_DIM, 2)), act),
            buf(&[0; 4], BufferUsage::Staging),
            buf(&f16s(3), BufferUsage::KvCache),
            buf(&f16s(4), BufferUsage::KvCache),
            buf(&vec![0; n * 4], act),
            buf(&[0; 4], act),
        ];
        Self {
            be_,
            plan: be_.compile(&g).unwrap(),
            ids: vec![x, qw, pos, kc, vc, dst, id],
            bufs,
        }
    }

    fn bindings(&self) -> Bindings<'_> {
        let mut b = Bindings::new();
        for (id, buf) in self.ids.iter().zip(&self.bufs) {
            b.bind(*id, buf.as_ref());
        }
        b
    }

    fn at(&self, pos: usize) {
        self.be_
            .upload(
                self.bufs[2].as_ref(),
                bytemuck::cast_slice(&[i32::try_from(pos).unwrap()]),
            )
            .unwrap();
    }

    /// Decode position `pos`: the output's bits.
    fn step(&self, pos: usize) -> Vec<u8> {
        self.at(pos);
        self.be_
            .execute(self.plan.as_ref(), &self.bindings())
            .unwrap();
        let mut out = vec![0u8; N_HEAD * HEAD_DIM * 4];
        self.be_.download(self.bufs[5].as_ref(), &mut out).unwrap();
        out
    }

    fn chain(&self, n: usize) -> Option<Vec<u32>> {
        self.be_
            .execute_chain(self.plan.as_ref(), &self.bindings(), n)
            .unwrap()
    }

    /// Segments of the kept tape, `None` without one.
    fn segments(&self) -> Option<usize> {
        let plan = self.plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
        let tape = plan.replay.lock().unwrap();
        tape.as_ref().map(|t| t.recorded.segment_count())
    }
}

/// A fast step of a split tape makes the next run record it again whole; a slow one after that
/// splits it again, and no fast step undoes that. The bits are those of a backend that never split.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_fast_split_decode_goes_whole_and_a_slow_one_splits_it_for_good() {
    const NAME: &str = "a_fast_split_decode_goes_whole_and_a_slow_one_splits_it_for_good";
    let (Some(be_), Some(plain)) = (paced_backend(NAME, true), paced_backend(NAME, true)) else {
        return;
    };
    let (decode, want) = (Decode::new(&be_, 40), Decode::new(&plain, 40));
    let mut pos = 0;
    let mut run = |ns: u64| {
        let got = timed(ns, || decode.step(pos));
        assert_eq!(got, want.step(pos), "position {pos}");
        pos += 1;
        (be_.decode_recordings(), decode.segments().unwrap())
    };
    // Not armed: whole, and a slow decode judges nothing.
    assert_eq!(run(SLOW_NS), (1, 1));
    // A 3 s prefill of 200 dispatches arms the 16-dispatch floor.
    be_.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 200);
    assert_eq!(be_.submit_dispatch_cap(), 16);
    let (recordings, segments) = run(FAST_NS);
    assert!(recordings == 2 && segments > 1, "{recordings} {segments}");
    assert_eq!(run(FAST_NS), (3, 1), "a fast decode did not go whole");
    assert_eq!(run(SLOW_NS), (3, 1), "the slow run itself is still whole");
    assert_eq!(
        run(FAST_NS),
        (4, segments),
        "a slow decode did not split again"
    );
    assert_eq!(run(FAST_NS), (4, segments), "slow is not final");
    assert_eq!(plain.decode_recordings(), 1);
}

/// Decode judged fast near the start is split again where a later turn starts far ahead, once:
/// that step vouches for the ones after it. The bits are those of a backend that never split.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_jump_in_depth_is_split_until_a_step_there_is_fast() {
    const NAME: &str = "a_jump_in_depth_is_split_until_a_step_there_is_fast";
    let (Some(be_), Some(plain)) = (paced_backend(NAME, true), paced_backend(NAME, true)) else {
        return;
    };
    be_.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 200);
    // A turn has a tape of its own, since a tape counts its position up by itself. How many
    // recordings the turn made, and the segments of each step.
    let turn = |positions: std::ops::Range<usize>| {
        let (decode, want) = (Decode::new(&be_, 40), Decode::new(&plain, 40));
        let before = be_.decode_recordings();
        let segments: Vec<usize> = positions
            .map(|pos| {
                let got = timed(FAST_NS, || decode.step(pos));
                assert_eq!(got, want.step(pos), "position {pos}");
                decode.segments().unwrap()
            })
            .collect();
        (be_.decode_recordings() - before, segments)
    };
    let (recordings, segments) = turn(0..2);
    let split = segments[0];
    assert!(split > 1);
    assert_eq!((recordings, segments), (2, vec![split, 1]));
    // Position 1 holds 2 rows, which vouch for 2 * 2 + 512, so position 515 is the last one. Each
    // step from there moves the limit along, and nothing is recorded again.
    assert_eq!(turn(515..540), (1, vec![1; 25]));
    // 540 rows vouch for 1,592, and position 1592 holds one more.
    assert_eq!(turn(1592..1595), (2, vec![split, 1, 1]), "after a jump");
    // Nearer than that it stays whole.
    assert_eq!(turn(3..5), (1, vec![1, 1]));
}

/// Two conversations on one backend: the shallow one's fast steps say nothing about the deep one.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_deep_plan_is_split_though_a_shallow_one_runs_whole() {
    const NAME: &str = "a_deep_plan_is_split_though_a_shallow_one_runs_whole";
    let Some(be_) = paced_backend(NAME, true) else {
        return;
    };
    let (shallow, deep) = (Decode::new(&be_, 40), Decode::new(&be_, 40));
    be_.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 200);
    let step = |decode: &Decode, pos, ns| {
        timed(ns, || decode.step(pos));
        decode.segments().unwrap()
    };
    assert!(step(&shallow, 0, FAST_NS) > 1);
    assert_eq!(step(&shallow, 1, FAST_NS), 1);
    assert!(step(&deep, FAR, SLOW_NS) > 1, "the deep plan ran whole");
    assert!(step(&shallow, 2, FAST_NS) > 1, "slow is not final for both");
}

/// Every layer counts towards the reach of a step, a recurrent one too.
#[test]
fn the_reach_of_a_step_counts_every_layer() {
    let RopeAttention { mut g, .. } = rope_attention(N_HEAD, 1, HEAD_DIM, ROWS);
    let (one, built) = layer_span(&g);
    assert_eq!(one, 1);
    let mut second = g
        .ops
        .iter()
        .find(|op| matches!(op, Op::Attention { .. }))
        .unwrap()
        .clone();
    let Op::Attention { kv_len, .. } = &mut second else {
        unreachable!()
    };
    *kv_len += 5;
    g.push(second);
    assert_eq!(layer_span(&g), (2, built + 5));
    // The recurrent layers of a hybrid model read no cache prefix.
    let t = g.internal(TensorDesc::new(vec![1, 4], DType::F32));
    g.push(Op::ShortConv {
        bcx: t,
        weight: t,
        state: t,
        dst: t,
        channels: 4,
        kernel: 3,
        rows: 1,
    });
    assert_eq!(layer_span(&g), (3, built + 5));
}

/// A chain over a tape of another cap declines and drops it, and runs once the tape is current.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_chain_declines_when_the_decode_cap_moved() {
    const NAME: &str = "a_chain_declines_when_the_decode_cap_moved";
    let Some(be_) = paced_backend(NAME, true) else {
        return;
    };
    let decode = Decode::new(&be_, 40);
    be_.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 200);
    assert_eq!(infr_core::Backend::max_decode_chain(&be_), 1);
    decode.at(0);
    assert!(timed(FAST_NS, || decode.chain(1)).is_some());
    // Decode runs whole from here, and its chain keeps the bound.
    assert_eq!(be_.decode_submit_cap(), 0);
    assert_eq!(infr_core::Backend::max_decode_chain(&be_), 1);
    assert_eq!(decode.chain(1), None, "a chain ran a tape of another cap");
    assert_eq!(decode.segments(), None, "the declined chain kept the tape");
    timed(FAST_NS, || decode.step(1));
    assert_eq!(decode.segments(), Some(1));
    decode.at(2);
    assert!(timed(FAST_NS, || decode.chain(1)).is_some());
    // So does one that jumped further than the fast steps vouch for.
    decode.at(FAR);
    assert_eq!(decode.chain(1), None, "a chain ran whole after a jump");
    assert_eq!(decode.segments(), None, "the declined chain kept the tape");
}

/// A chain of `n` steps is judged by the time of one.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_chain_is_judged_by_the_time_of_one_step() {
    const NAME: &str = "a_chain_is_judged_by_the_time_of_one_step";
    let Some(be_) = paced_backend(NAME, true) else {
        return;
    };
    let decode = Decode::new(&be_, 0);
    // A cap of 250 dispatches, which several of these short steps fit.
    be_.observe_forward(infr_core::SUBMIT_DANGER_NS, 1000);
    decode.at(0);
    let ids = timed(4 * FAST_NS, || decode.chain(4));
    assert_eq!(ids.map(|i| i.len()), Some(4));
    assert_eq!(
        be_.shared.decode_pacing().pace,
        crate::pacing::DecodePace::Fast(decode_reach(1, 1))
    );
}

/// The static path judges a single-token forward by the same rule, and a prefill not at all.
#[test]
#[ignore = "requires a Vulkan-capable GPU"]
fn a_static_decode_is_judged_and_a_prefill_is_not() {
    use crate::pacing::DecodePace;
    const NAME: &str = "a_static_decode_is_judged_and_a_prefill_is_not";
    let Some(be_) = paced_backend(NAME, false) else {
        return;
    };
    be_.observe_forward(3 * infr_core::SUBMIT_DANGER_NS, 200);
    let pace = || be_.shared.decode_pacing().pace;
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![2, 64], DType::F32));
    let w = g.weight(TensorDesc::new(vec![64, 64], DType::F32));
    let y = g.output(TensorDesc::new(vec![2, 64], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 2,
        in_f: 64,
        out_f: 64,
        w_off: 0,
    });
    let bound = [
        (x, infr_testkit::f32_bytes(&[0.5; 128])),
        (w, infr_testkit::f32_bytes(&[0.5; 64 * 64])),
    ];
    timed(FAST_NS, || {
        infr_testkit::run_graph(&be_, &g, &bound, y, 128)
    });
    assert_eq!(pace(), DecodePace::Unjudged, "a prefill judged decode");

    let decode = Decode::new(&be_, 40);
    let cuts = || be_.segment_cuts().watchdog;
    let before = cuts();
    timed(FAST_NS, || decode.step(0));
    assert_eq!(pace(), DecodePace::Fast(decode_reach(1, 1)));
    let split = cuts();
    assert!(split > before, "the first decode was not split");
    timed(FAST_NS, || decode.step(FAR));
    let jumped = cuts();
    assert!(jumped > split, "a jump in depth ran whole");
    assert_eq!(pace(), DecodePace::Fast(decode_reach(1, FAR + 1)));
    let split = jumped;
    timed(SLOW_NS, || decode.step(0));
    assert_eq!(cuts(), split, "a fast decode was split");
    assert_eq!(pace(), DecodePace::Slow);
    timed(FAST_NS, || decode.step(0));
    assert!(cuts() > split, "a slow decode was not split again");
}
