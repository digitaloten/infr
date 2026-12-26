//! The replayed decode's combine (`attn_combine_live` and its `_q8`, `_fast` and `_fast_q8`
//! builds), on a capacity recorded once and replayed at growing lengths.
//!
//! The first pass is `attn_partial_dynac` throughout, so an output is held to the reference, the
//! bound and the floor of `attn_partial`'s shape at the chunk the prologue takes for the length.
//! A Q8 build also stores the output's activation blocks: their codes and scales have to be the
//! host quantizer's on the output the GPU itself wrote, and their sums within its bound.

use super::super::direct::{down, down_f32, open_op, up_f32};
use super::super::elementwise::device_of;
use super::super::moe::{Stored, judge_quant};
use super::*;
use crate::attn_chunk::{replay_stride, static_chunk};
use std::collections::BTreeSet;

const NKV: usize = 2;
/// Written into and behind every scratch buffer: NaN, so a partial that is read before it is
/// written, or addressed by another stride, shows in the output.
const JUNK: f32 = f32::NAN;
/// Elements past the end of each scratch buffer, which must keep [`JUNK`].
const GUARD: usize = 64;

/// One recorded capacity: heads, head dim, the chunk floor it bakes, the chunks it holds, and the
/// lengths it is replayed at, growing.
struct Tape {
    nh: usize,
    hd: usize,
    chunk: usize,
    n_chunks: usize,
    lens: &'static [usize],
}

/// Head dims that are a multiple of 32 (one 32-lane tile a block) and that are not, a live count
/// on each side of the loops' batches of 4 and 8, the most chunks a short span can count (63 at a
/// floor of 1) and more than that behind a long one (65 at a floor of 64).
/// Sixteen heads each: a score's error moves all of its head's outputs together, so the RMS has as
/// many independent samples as there are heads, and with four it strays to 1.8 times the floor.
const TAPES: &[Tape] = &[
    Tape {
        nh: 16,
        hd: 64,
        chunk: 16,
        n_chunks: 40,
        lens: &[1, 16, 17, 65, 113, 129, 640],
    },
    Tape {
        nh: 16,
        hd: 72,
        chunk: 16,
        n_chunks: 40,
        lens: &[3, 47, 130, 640],
    },
    Tape {
        nh: 16,
        hd: 128,
        chunk: 1,
        n_chunks: 700,
        lens: &[1, 5, 31, 63, 64, 700],
    },
    Tape {
        nh: 16,
        hd: 128,
        chunk: 64,
        n_chunks: 513,
        lens: &[4095, 4096, 16449, 32832],
    },
    Tape {
        nh: 16,
        hd: 256,
        chunk: 16,
        n_chunks: 65,
        lens: &[9, 511, 1040],
    },
];

impl Tape {
    /// The attention of the first `len` keys, which the reference and floor are of.
    fn case(&self, len: usize) -> AttnCase {
        AttnCase::attention(
            "attn_decode",
            (1, len, self.nh, NKV, self.hd),
            "attn_partial",
            &[],
        )
    }

    fn capacity(&self) -> usize {
        self.chunk * self.n_chunks
    }

    /// The chunks the prologue counts at `len` keys.
    fn live(&self, len: usize) -> usize {
        len.div_ceil(static_chunk(len, self.chunk))
    }

    /// The reference at `len` keys, and the noise floor of the host shape against it.
    fn side(&self, len: usize, inp: &AttnInputs, prec: &Precision) -> (RowRef, f64) {
        let case = self.case(len);
        let chunk = static_chunk(len, self.chunk);
        let order = attn_order_of("attn_partial", &case, Some(chunk));
        let scale = scale_f32(self.hd);
        let reference =
            attention_reference(&case, inp, prec, &order, f64::from(scale)).expect("a reference");
        let r = roundings(prec).expect("roundings");
        let floor = attention_floor(&case, inp, &r, &order, CoopmatUnit::Unmodelled, scale);
        let floor = reference.score(&floor).rms_ratio;
        (reference, floor)
    }

    fn label(&self) -> String {
        format!(
            "nh={} hd={} floor={} chunks={}",
            self.nh, self.hd, self.chunk, self.n_chunks
        )
    }
}

/// Fails if a combine that leaves something out would pass at `len` keys: any one of the live
/// chunks, all but each head's heaviest, or the partials of every head but the first. So every
/// chunk carries weight that shows, and no two heads ask or hold the same.
fn assert_nothing_is_hidden(
    tape: &Tape,
    len: usize,
    inp: &AttnInputs,
    (reference, floor): &(RowRef, f64),
) {
    let (hd, live) = (tape.hd, tape.live(len));
    let chunk = static_chunk(len, tape.chunk);
    let scale = f64::from(scale_f32(hd));
    let hidden = |what: &str, out: &[f32]| {
        let score = reference.score(out).with_floor(*floor);
        assert!(
            score.verdict().is_err(),
            "{} keys={len}: {what} stays within the bound ({score})",
            tape.label()
        );
    };
    let first: Vec<f32> = reference.want[..hd].iter().map(|&x| x as f32).collect();
    hidden("head 0 for every head", &first.repeat(tape.nh));
    if live == 1 {
        return;
    }
    // Per head: each chunk's weight, and its weighted values.
    let heads: Vec<(Vec<f64>, Vec<f64>)> = (0..tape.nh)
        .map(|h| {
            let q = &inp.q[h * hd..][..hd];
            let at = |j: usize| (j * NKV + h / (tape.nh / NKV)) * hd;
            let score = |j: usize| -> f64 {
                let k = &inp.k[at(j)..][..hd];
                scale
                    * q.iter()
                        .zip(k)
                        .map(|(&a, &b)| f64::from(a) * f64::from(b))
                        .sum::<f64>()
            };
            let scores: Vec<f64> = (0..len).map(score).collect();
            let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let (mut weight, mut value) = (vec![0.0; live], vec![0.0; live * hd]);
            for (j, s) in scores.iter().enumerate() {
                let (c, p) = (j / chunk, (s - max).exp());
                weight[c] += p;
                for (x, &v) in value[c * hd..][..hd].iter_mut().zip(&inp.v[at(j)..][..hd]) {
                    *x += p * f64::from(v);
                }
            }
            (weight, value)
        })
        .collect();
    let over = |keep: &dyn Fn(&[f64], usize) -> bool| -> Vec<f32> {
        let mut out = Vec::with_capacity(tape.nh * hd);
        for (weight, value) in &heads {
            let kept: Vec<usize> = (0..live).filter(|&c| keep(weight, c)).collect();
            let sum: f64 = kept.iter().map(|&c| weight[c]).sum();
            out.extend(
                (0..hd)
                    .map(|d| (kept.iter().map(|&c| value[c * hd + d]).sum::<f64>() / sum) as f32),
            );
        }
        out
    };
    for left_out in 0..live {
        hidden(
            &format!("leaving out chunk {left_out}"),
            &over(&|_, c| c != left_out),
        );
    }
    hidden(
        "each head's heaviest chunk alone",
        &over(&|weight, c| weight.iter().all(|&w| w <= weight[c])),
    );
}

/// The combine a replay dispatches.
fn build(fast: bool, q8: bool) -> &'static str {
    match (fast, q8) {
        (false, false) => "attn_combine_live",
        (false, true) => "attn_combine_live_q8",
        (true, false) => "attn_combine_live_fast",
        (true, true) => "attn_combine_live_fast_q8",
    }
}

/// Every replayed combine: what a run has to dispatch.
fn is_replayed_combine(stem: &str) -> bool {
    stem.starts_with("attn_combine_live")
}

/// A backend with the packed combine on or off, whose first pass is `attn_partial_dynac`.
fn backend(fast: bool) -> Option<VulkanBackend> {
    let mut cfg = infr_testkit::env_config();
    let tune = &mut cfg.kernels.vulkan.tune;
    tune.pin("attn_decode.enabled", "false");
    tune.pin(
        "attn_split.combine_fast",
        if fast { "true" } else { "false" },
    );
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(Arc::new(cfg)))
}

/// Replay `tape` on `be` at each of its lengths, in one set of buffers: the output, and for `q8`
/// its activation blocks.
fn replay(
    be: &VulkanBackend,
    tape: &Tape,
    inp: &AttnInputs,
    q8: bool,
) -> Vec<(Vec<f32>, Option<Stored>)> {
    let &Tape {
        nh,
        hd,
        chunk,
        n_chunks,
        lens,
    } = tape;
    let cap = tape.capacity();
    let scale = scale_f32(hd);
    let f16s = |x: &[f32], usage| {
        let b = be.alloc(x.len() * 2, usage).expect("alloc");
        be.upload(b.as_ref(), &infr_testkit::f16_bytes(x))
            .expect("upload");
        b
    };
    let q = f16s(&inp.q, BufferUsage::Activations);
    let k = f16s(&inp.k, BufferUsage::KvCache);
    let v = f16s(&inp.v, BufferUsage::KvCache);
    let stride = replay_stride(be.tuning().attn_combine_fast, chunk, n_chunks);
    let sizes = [nh * stride, nh * stride, nh * stride * hd];
    let scratch = sizes.map(|n| up_f32(be, &vec![JUNK; n + GUARD], BufferUsage::Activations));
    let [pm, pl, pacc] = &scratch;
    let new = |bytes: usize| be.alloc(bytes, BufferUsage::Activations).expect("alloc");
    let args = new(16);
    let n = nh * hd;
    let blocks = n / 32;
    let mut outs = Vec::new();
    for &len in lens {
        assert!(len <= cap, "{}: {len} keys", tape.label());
        let params = new(8);
        be.upload(
            params.as_ref(),
            bytemuck::cast_slice(&[len as u32 - 1, len as u32]),
        )
        .expect("upload");
        let o = new(n * 4);
        let (qa, dact, sact) = (new(n), new(blocks * 2 + 4), new(blocks * 2 + 4));
        let rec = be.recorder().expect("a recorder");
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh, chunk, 0);
        // SAFETY: the prologue above wrote `args` for this call, `len` is within
        // `n_chunks * chunk`, and `finish` waits while every buffer is held.
        unsafe {
            if q8 {
                rec.attn_kv_split_dynac_q8(
                    q.as_ref(),
                    k.as_ref(),
                    v.as_ref(),
                    o.as_ref(),
                    qa.as_ref(),
                    dact.as_ref(),
                    sact.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    params.as_ref(),
                    args.as_ref(),
                    cap,
                    nh,
                    NKV,
                    hd,
                    chunk,
                    n_chunks,
                    scale,
                    0,
                    false,
                    0,
                );
            } else {
                rec.attn_kv_split_dynac(
                    q.as_ref(),
                    k.as_ref(),
                    v.as_ref(),
                    o.as_ref(),
                    pm.as_ref(),
                    pl.as_ref(),
                    pacc.as_ref(),
                    params.as_ref(),
                    args.as_ref(),
                    cap,
                    nh,
                    NKV,
                    hd,
                    chunk,
                    n_chunks,
                    scale,
                    0,
                    false,
                    0,
                );
            }
        }
        rec.finish().expect("the replayed attention");
        let half = |b: &dyn Buffer| -> Vec<u16> {
            bytemuck::cast_slice(&down(be, b, blocks * 2)).to_vec()
        };
        let stored = q8.then(|| Stored {
            codes: bytemuck::cast_slice(&down(be, qa.as_ref(), n)).to_vec(),
            dact: half(dact.as_ref()),
            sact: half(sact.as_ref()),
            hres: vec![[0.0; 2]; blocks],
        });
        outs.push((down_f32(be, o.as_ref(), n), stored));
    }
    for (b, n) in scratch.iter().zip(sizes) {
        let all = down_f32(be, b.as_ref(), n + GUARD);
        assert!(
            all[n..].iter().all(|x| x.to_bits() == JUNK.to_bits()),
            "{}: wrote past a scratch of {n}",
            tape.label()
        );
    }
    outs
}

#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_combine_live_builds_match_their_emulation() {
    let mut ran = BTreeSet::new();
    let mut failures = Vec::new();
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        // Both sides depend on the length alone: they are made once, for the four builds.
        let mut sides: Option<Vec<(RowRef, f64)>> = None;
        for (fast, q8) in [(false, false), (true, false), (false, true), (true, true)] {
            // The Q8 builds take whole blocks of 32 dims.
            if q8 && !tape.hd.is_multiple_of(32) {
                continue;
            }
            let Some(be) = backend(fast) else {
                assert!(ran.is_empty(), "no device opened after {ran:?}");
                say!("SKIPPED the replayed combines: no Vulkan device");
                return;
            };
            open_op(&be);
            let outs = replay(&be, tape, &inp, q8);
            be.precision_log().end_op();
            let stem = build(fast, q8);
            let combines: Vec<&str> = be
                .built_kernel_names()
                .into_iter()
                .filter(|k| k.starts_with("attn_combine"))
                .collect();
            assert_eq!(combines, [stem], "{}", tape.label());
            // The log keeps one tag for the replays' equal dispatches; another kernel or descriptor
            // would add one.
            let (prec, _) = check_dispatch(&be.precision_log().tags(), "attn_partial_dynac")
                .unwrap_or_else(|why| panic!("{} `{stem}`: {why}", tape.label()));
            let sides = sides.get_or_insert_with(|| {
                let of = |&len: &usize| {
                    let side = tape.side(len, &inp, &prec);
                    assert_nothing_is_hidden(tape, len, &inp, &side);
                    side
                };
                tape.lens.iter().map(of).collect()
            });
            for ((&len, (got, stored)), (reference, floor)) in
                tape.lens.iter().zip(&outs).zip(sides.iter())
            {
                let label = format!("{} keys={len} live={}", tape.label(), tape.live(len));
                let score = reference.score(got).with_floor(*floor);
                let codes = stored.as_ref().map_or(Ok(()), |s| {
                    judge_quant(&[&got[..]], s, got.len(), false).verdict()
                });
                let verdict = score.verdict().and(codes);
                say!(
                    "attn_combine_live {label:<52} {stem:<26} {} {score} on {}",
                    if verdict.is_ok() { "PASS" } else { "FAIL" },
                    device_of(&be)
                );
                if let Err(why) = verdict {
                    failures.push(format!("{label} `{stem}`: {why}"));
                }
            }
            ran.insert(stem);
        }
    }
    assert!(
        failures.is_empty(),
        "attn_combine_live:\n{}",
        failures.join("\n")
    );
    assert_built_stems_are_cased(is_replayed_combine, ran);
}

/// The packed combine reduces its workgroup's max over one subgroup, so its pipelines must hold the
/// 32 invocations of a workgroup in one: pinned to 32 lanes, or to 64 under the wave64 emulation.
/// The plain unquantized build needs no pin, which is why this one must not inherit its call.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_packed_combine_pins_a_whole_workgroup_to_a_subgroup() {
    let Some(be) = backend(true) else {
        return;
    };
    let tape = &TAPES[0];
    let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
    for q8 in [false, true] {
        replay(&be, tape, &inp, q8);
    }
    let width = if be.shared.wave64 { 64 } else { 32 };
    let kernels = be.shared.kernels.lock().unwrap();
    for stem in ["attn_combine_live_fast", "attn_combine_live_fast_q8"] {
        let built = kernels
            .get(stem)
            .unwrap_or_else(|| panic!("{stem} never ran"));
        for k in built.values() {
            assert_eq!(k.pin.map(|p| p.size), Some(width), "{stem}");
        }
    }
}

/// The tapes reach every edge of the combine's loops: live counts below, at and past its batches of
/// 4 and 8 and its 32 lanes, the most chunks a short span can count, and more behind a long one;
/// and every build is named by [`build`].
#[test]
fn the_combine_tapes_reach_every_loop_edge_and_build() {
    let live: BTreeSet<usize> = TAPES
        .iter()
        .flat_map(|t| t.lens.iter().map(|&len| t.live(len)))
        .collect();
    for count in [1, 2, 5, 8, 9, 31, 32, 63, 65] {
        assert!(live.contains(&count), "no tape counts {count}: {live:?}");
    }
    let builds = [(false, false), (false, true), (true, false), (true, true)];
    assert_built_stems_are_cased(
        is_replayed_combine,
        builds.map(|(fast, q8)| build(fast, q8)),
    );
}

/// The bound sees every chunk and every head of the tapes ([`assert_nothing_is_hidden`]). The spans
/// past 4096 keys cost minutes on the host in a debug build; the GPU run holds those.
#[test]
fn the_bound_sees_every_chunk_and_head_of_the_tapes() {
    let prec = row_of(TABLE, "attn_partial").unwrap().allowed[0];
    for tape in TAPES {
        let inp = attn_inputs(&tape.case(tape.capacity()), 0xc0b1);
        for &len in tape.lens.iter().filter(|&&len| len <= 4096) {
            let side = tape.side(len, &inp, &prec);
            assert_nothing_is_hidden(tape, len, &inp, &side);
        }
    }
}
