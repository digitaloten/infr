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
        // Exact two-tile (128), partial half-0 crossing 32 rows (161, nr1=33), partial half-1
        // (165, nr1=37), and three-tile (192).
        for m in [128usize, 161, 165, 192] {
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
    // m=128 (full scaled tiles), m=161 (nr1=33: half-0 + half-1 partial scaled),
    // m=165 (nr1=37: half-0 + half-1 partial scaled).
    for (m, loud_rows) in [
        (128usize, vec![5usize, 40, 100]),
        (161usize, vec![128usize, 160]),
        (165usize, vec![128usize, 164]),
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
fn cmm64_scaled_row_flag_detects_each_simdgroup_and_clean_tile() {
    // Nine full 64-row tiles (m=576): tiles 0..=7 each have a single loud row (> f16::MAX) in
    // one distinct simdgroup (lr1 = tid >> 2 maps sgid to rows 8*sgid..8*sgid+7), so dropping any
    // term from `sg_scaled[0] | ... | sg_scaled[7]` fails; tile 8 (rows 512..575) has no loud rows
    // and takes the direct full-tile `simdgroup_store` path.
    let (m, in_f, out_f) = (576usize, 256usize, 128usize);
    let wbytes = synth_q4k(out_f * in_f, 955);
    let mut xs = rand_f32(m * in_f, 956);
    for t in 0..8usize {
        let r = 64 * t + 8 * t + 3;
        for c in 0..in_f {
            xs[r * in_f + c] *= 1.0e5;
        }
    }
    check_cmm64_dispatch_and_parity(
        DType::Q4K,
        wbytes,
        (m, in_f, out_f),
        &xs,
        ("linear_q4k_cmm64", "linear_q4k_cmm"),
        2.5e-3,
    );
}

#[test]
#[ignore = "requires a Metal GPU"]
fn cmm64_routes_even_strips_from_m128_and_keeps_below_or_odd_on_cmm() {
    // out_f=5120 makes m=32 take split-K (base_tgs=80), m=64/127 and odd 32-row strip counts
    // (129, 160, 193, 224) take plain cmm, and even strip counts >= 128 (128, 161, 192, 225) take
    // cmm64.
    let (in_f, out_f) = (256usize, 5120usize);
    let wbytes = synth_q4k(out_f * in_f, 970);
    for (m, want, forbid) in [
        (32usize, "linear_q4k_cmm_ks", "linear_q4k_cmm64"),
        (64usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (127usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (128usize, "linear_q4k_cmm64", "linear_q4k_cmm"),
        (129usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (160usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (161usize, "linear_q4k_cmm64", "linear_q4k_cmm"),
        (192usize, "linear_q4k_cmm64", "linear_q4k_cmm"),
        (193usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (224usize, "linear_q4k_cmm", "linear_q4k_cmm64"),
        (225usize, "linear_q4k_cmm64", "linear_q4k_cmm"),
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
