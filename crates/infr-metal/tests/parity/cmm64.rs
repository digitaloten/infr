//! Parity and dispatch tests for the wide-prefill 64x64 cooperative quantized GEMM
//! (`linear_*_cmm64`).

use super::linear::{f16_row_rounded, ref_linear};
use super::quant_synth::{quantize_q8_0, synth_q4k, synth_q5_0, synth_q6k};
use super::*;
use infr_gguf::dequant::dequant_block;

fn check_cmm64_dispatch_and_parity(
    dtype: DType,
    wbytes: Vec<u8>,
    (m, in_f, out_f): (usize, usize, usize),
    xs: &[f32],
    (must_run, must_not_run): (&str, &str),
    tol: f32,
) {
    let wref: Vec<f32> = dequant_block(dtype, &wbytes)
        .unwrap()
        .into_iter()
        .map(|v| half::f16::from_f32(v).to_f32())
        .collect();
    let xs_ref = f16_row_rounded(xs, m, in_f);
    let reference = ref_linear(&xs_ref, &wref, m, in_f, out_f);

    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![m, in_f], DType::F32));
    let w = g.weight(TensorDesc::new(vec![out_f, in_f], dtype));
    let dst = g.output(TensorDesc::new(vec![m, out_f], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst,
        m: m as u32,
        in_f: in_f as u32,
        out_f: out_f as u32,
        w_off: 0,
    });
    let bound = vec![(x, f32_bytes(xs)), (w, wbytes)];
    let be = MetalBackend::new_with(Arc::new(Config::default())).expect("metal backend");
    be.observe_dispatches(true);
    let mtl = run(&be, &g, &bound, dst, m * out_f);
    let names = be.dispatched_kernel_names();
    be.observe_dispatches(false);
    assert!(
        names.contains(&must_run),
        "{dtype:?} m={m}: expected `{must_run}`, saw {names:?}"
    );
    assert!(
        !names.contains(&must_not_run),
        "{dtype:?} m={m}: unexpectedly saw `{must_not_run}` in {names:?}"
    );
    for (i, (&r, &got)) in reference.iter().zip(mtl.iter()).enumerate() {
        assert!(
            got.is_finite(),
            "{dtype:?} m={m} elem {i}: non-finite metal={got} (ref={r})"
        );
        let err = (r - got).abs() / r.abs().max(1.0);
        assert!(
            err <= tol,
            "{dtype:?} m={m} elem {i}: ref={r} metal={got} err={err:.6e} > {tol:.6e}"
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn cmm64_covers_full_partial_and_multi_tile_shapes_across_quants() {
    let (in_f, out_f) = (256usize, 128usize);
    let q8_bytes = {
        let wf = rand_f32(out_f * in_f, 904);
        quantize_q8_0(&wf)
    };
    for (dtype, wbytes, cmm64_k, cmm_k, seed) in [
        (
            DType::Q4K,
            synth_q4k(out_f * in_f, 901),
            "linear_q4k_cmm64",
            "linear_q4k_cmm",
            910u64,
        ),
        (
            DType::Q5_0,
            synth_q5_0(out_f * in_f, 902),
            "linear_q5_0_cmm64",
            "linear_q5_0_cmm",
            920u64,
        ),
        (
            DType::Q6K,
            synth_q6k(out_f * in_f, 903),
            "linear_q6k_cmm64",
            "linear_q6k_cmm",
            930u64,
        ),
        (
            DType::Q8_0,
            q8_bytes,
            "linear_q8_0_cmm64",
            "linear_q8_0_cmm",
            940u64,
        ),
    ] {
        // Exact tile (64), partial half-0 (65, nr1=1), partial crossing half-1 (97, nr1=33),
        // and multi-tile (128).
        for m in [64usize, 65, 97, 128] {
            let xs = rand_f32(m * in_f, seed + m as u64);
            check_cmm64_dispatch_and_parity(
                dtype,
                wbytes.clone(),
                (m, in_f, out_f),
                &xs,
                (cmm64_k, cmm_k),
                1e-3,
            );
        }
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn cmm64_scales_loud_rows_in_full_and_both_partial_epilogue_halves() {
    let (in_f, out_f) = (256usize, 128usize);
    let wbytes = synth_q4k(out_f * in_f, 950);
    // m=64 (full scaled tile), m=65 (half-0 partial scaled), m=97 (half-0 + half-1 partial scaled).
    for (m, loud_rows) in [
        (64usize, vec![5usize, 40]),
        (65usize, vec![64usize]),
        (97usize, vec![64usize, 96]),
    ] {
        let mut xs = rand_f32(m * in_f, 960 + m as u64);
        for r in loud_rows {
            for c in 0..in_f {
                xs[r * in_f + c] *= 1.0e5;
            }
        }
        check_cmm64_dispatch_and_parity(
            DType::Q4K,
            wbytes.clone(),
            (m, in_f, out_f),
            &xs,
            ("linear_q4k_cmm64", "linear_q4k_cmm"),
            2.5e-3,
        );
    }
}

#[test]
#[ignore = "requires a Metal GPU"]
fn cmm64_routes_at_m64_and_keeps_below_on_cmm() {
    // out_f=5120 makes m=32 take split-K (base_tgs=80) and m=63 take plain cmm (base_tgs=160),
    // while m=64 takes cmm64.
    let (in_f, out_f) = (256usize, 5120usize);
    let wbytes = synth_q4k(out_f * in_f, 970);
    for (m, want, forbid) in [
        (32usize, "linear_q4k_cmm_ks", "linear_q4k_cmm64"),
        (63usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (64usize, "linear_q4k_cmm64", "linear_q4k_cmm"),
    ] {
        let xs = rand_f32(m * in_f, 980 + m as u64);
        check_cmm64_dispatch_and_parity(
            DType::Q4K,
            wbytes.clone(),
            (m, in_f, out_f),
            &xs,
            (want, forbid),
            1e-3,
        );
    }
}
