//! The replayed decode's combine under `attn_split.combine_fast` (`attn_combine_live_fast[_q8]`):
//! bit for bit the plain builds, on a scratch laid out by the packed stride.

use super::*;
use crate::attn_chunk::replay_stride;

const NKV: usize = 2;
/// Written behind and into every scratch buffer: NaN, so a partial read before it is written, or
/// addressed by another stride, shows in the output.
const JUNK: f32 = f32::NAN;
/// Elements past the end of each scratch buffer, which must keep [`JUNK`].
const GUARD: usize = 64;

/// The backend with the packed combine on or off.
fn backend(fast: bool) -> Option<VulkanBackend> {
    let mut cfg = crate::test_config();
    let value = if fast { "true" } else { "false" };
    cfg.kernels
        .vulkan
        .tune
        .pin("attn_split.combine_fast", value);
    infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))
}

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
const TAPES: &[Tape] = &[
    Tape {
        nh: 4,
        hd: 64,
        chunk: 16,
        n_chunks: 40,
        lens: &[1, 16, 17, 65, 113, 129, 640],
    },
    Tape {
        nh: 4,
        hd: 72,
        chunk: 16,
        n_chunks: 40,
        lens: &[3, 47, 130, 640],
    },
    Tape {
        nh: 4,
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
        nh: 4,
        hd: 256,
        chunk: 16,
        n_chunks: 65,
        lens: &[9, 511, 1040],
    },
];

/// What one replay writes: the output, then the Q8 build's output, codes, scales and sums, as bits.
type Out = (Vec<u32>, Option<[Vec<u8>; 4]>);

/// Replay `tape` on `be` at each of its lengths, in one set of buffers.
fn replay(be: &VulkanBackend, tape: &Tape) -> Vec<Out> {
    let &Tape {
        nh,
        hd,
        chunk,
        n_chunks,
        lens,
    } = tape;
    // A ladder-valued `decode_gqa_heads` reads it, and no sweep may run with a recording open.
    let _ = be.llc();
    let cap = chunk * n_chunks;
    let stride = replay_stride(be.tuning().attn_combine_fast, chunk, n_chunks);
    let f16s = |n: usize, seed: u64| -> Vec<u8> {
        let mut r = rngr::XorShift64::new(seed);
        (0..n)
            .flat_map(|_| half::f16::from_f32(r.next_f32() * 3.0 - 1.5).to_le_bytes())
            .collect()
    };
    let upload = |bytes: &[u8]| -> Box<dyn Buffer> {
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytes).unwrap();
        b
    };
    let q = upload(&f16s(nh * hd, 7));
    let k = upload(&f16s(cap * NKV * hd, 11));
    let v = upload(&f16s(cap * NKV * hd, 13));
    let sizes = [nh * stride, nh * stride, nh * stride * hd];
    let scratch = sizes.map(|n| upload(bytemuck::cast_slice(&vec![JUNK; n + GUARD])));
    let [pm, pl, pacc] = &scratch;
    let args = be.alloc(16, BufferUsage::Activations).unwrap();
    let n = nh * hd;
    let q8 = hd.is_multiple_of(32);
    let read = |b: &dyn Buffer, bytes: usize| -> Vec<u8> {
        let mut out = vec![0u8; bytes];
        be.download(b, &mut out).unwrap();
        out
    };
    let mut outs = Vec::new();
    for &len in lens {
        assert!(len <= cap);
        let params = upload(bytemuck::cast_slice(&[len as u32 - 1, len as u32]));
        let new = |bytes: usize| be.alloc(bytes, BufferUsage::Activations).unwrap();
        let (o, oq) = (new(n * 4), new(n * 4));
        let (qa, dact, sact) = (new(n), new(n / 32 * 2 + 4), new(n / 32 * 2 + 4));
        let rec = be.recorder().unwrap();
        // The head count follows the recording's capacity, as one recording keeps one kernel.
        let gqa = rec.attn_split_replay_gqa_heads(cap, nh, NKV, hd, chunk, 0, false, false);
        rec.attn_live_prologue(params.as_ref(), args.as_ref(), nh / gqa, chunk, 0);
        // SAFETY: the prologue above wrote `args` for these calls, `len` is within
        // `n_chunks * chunk`, and `finish` waits while every buffer is held.
        unsafe {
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
                0.0,
                0,
                false,
                0,
            );
            if q8 {
                rec.attn_kv_split_dynac_q8(
                    q.as_ref(),
                    k.as_ref(),
                    v.as_ref(),
                    oq.as_ref(),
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
                    0.0,
                    0,
                    false,
                    0,
                );
            }
        }
        rec.finish().unwrap();
        let bits: Vec<u32> = bytemuck::cast_slice(&read(o.as_ref(), n * 4)).to_vec();
        let what = format!("nh {nh} hd {hd} floor {chunk} x {n_chunks} at {len}");
        assert!(
            bits.iter().all(|&b| f32::from_bits(b).is_finite()),
            "{what}"
        );
        let packed = q8.then(|| {
            let blocks = n / 32 * 2;
            [
                read(oq.as_ref(), n * 4),
                read(qa.as_ref(), n),
                read(dact.as_ref(), blocks),
                read(sact.as_ref(), blocks),
            ]
        });
        outs.push((bits, packed));
    }
    for (b, n) in scratch.iter().zip(sizes) {
        let all: Vec<f32> = bytemuck::cast_slice(&read(b.as_ref(), (n + GUARD) * 4)).to_vec();
        assert!(
            all[n..].iter().all(|x| x.to_bits() == JUNK.to_bits()),
            "hd {hd}: wrote past a scratch of {n}"
        );
    }
    outs
}

/// A capacity recorded once and replayed at growing lengths gives the plain combine's bits at every
/// one of them, output and Q8 activation blocks, from a scratch no larger than the packed stride.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn the_packed_combine_is_bit_identical_while_a_recording_grows() {
    let (Some(plain), Some(fast)) = (backend(false), backend(true)) else {
        return;
    };
    for tape in TAPES {
        let (want, got) = (replay(&plain, tape), replay(&fast, tape));
        for ((len, want), got) in tape.lens.iter().zip(&want).zip(&got) {
            let what = format!("nh {} hd {} at {len} keys", tape.nh, tape.hd);
            let off = want.0.iter().zip(&got.0).filter(|(a, b)| a != b).count();
            assert_eq!(off, 0, "{what}: outputs differ");
            assert!(want.1 == got.1, "{what}: the Q8 blocks differ");
        }
    }
    for (be, on) in [(&plain, false), (&fast, true)] {
        let built = be.built_kernel_names();
        for (stem, packed) in [
            ("attn_combine_live", false),
            ("attn_combine_live_q8", false),
            ("attn_combine_live_fast", true),
            ("attn_combine_live_fast_q8", true),
        ] {
            assert_eq!(built.contains(&stem), packed == on, "{stem}: {built:?}");
        }
    }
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
    replay(&be, &TAPES[0]);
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
