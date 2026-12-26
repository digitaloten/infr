//! Which prefill attention takes the 8x8x16 cooperative-matrix kernel (`attn_flash.cm8`).

use super::*;

/// Tuning parameters and the values they are pinned to.
type Pins<'a> = &'a [(&'a str, &'a str)];

/// One causal prefill `Op::Attention` of `hd`-wide heads, 100 rows behind 300 keys; its output.
fn run_prefill(be_: &VulkanBackend, hd: usize) -> Vec<f32> {
    let (rows, kv, nh, nkv) = (100usize, 300usize, 8usize, 2usize);
    let half = |n: usize| -> Vec<u8> {
        (0..n)
            .flat_map(|i| half::f16::from_f32(((i % 29) as f32 - 14.0) * 0.05).to_le_bytes())
            .collect()
    };
    let mut g = Graph::new();
    let q = g.input(TensorDesc::new(vec![rows, nh * hd], DType::F16));
    let k_cache = g.input(TensorDesc::new(vec![kv, nkv * hd], DType::F16));
    let v_cache = g.input(TensorDesc::new(vec![kv, nkv * hd], DType::F16));
    let dst = g.output(TensorDesc::new(vec![rows, nh * hd], DType::F32));
    g.push(Op::Attention {
        q,
        k_cache,
        v_cache,
        dst,
        rows: rows as u32,
        kv_len: kv as u32,
        n_head: nh as u32,
        n_kv: nkv as u32,
        head_dim: hd as u32,
        scale: 1.0 / (hd as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: (kv - rows) as u32,
        sinks: None,
        key_bias: None,
        comp: None,
    });
    let bound = [
        (q, half(rows * nh * hd)),
        (k_cache, half(kv * nkv * hd)),
        (v_cache, half(kv * nkv * hd)),
    ];
    let out = infr_testkit::run_graph(be_, &g, &bound, dst, rows * nh * hd);
    assert!(out.iter().all(|x| x.is_finite()), "hd {hd}");
    out
}

/// The attention kernels an op of `hd`-wide heads builds on a backend with `tune` pinned and
/// cooperative matrices on or masked off, and whether the device has the 8x8x16 tile for it;
/// `None` without a GPU.
fn attention_kernels(
    tune: Pins<'_>,
    coopmat: bool,
    hd: usize,
) -> Option<(Vec<&'static str>, bool)> {
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.coopmat = coopmat;
    for &(k, v) in tune {
        cfg.kernels.vulkan.tune.pin(k, v);
    }
    let be_ = infr_testkit::gpu_or_skip_noted(VulkanBackend::new_with(std::sync::Arc::new(cfg)))?;
    run_prefill(&be_, hd);
    // Device init turns the parameter off where the tile or its pin is missing.
    let tile = be_.tuning().flash_cm8;
    assert!(
        !tile || be_.attn_cm8_ready(),
        "the device has the 8x8x16 tile and its layout probe refused it"
    );
    Some((be_.built_kernel_names(), tile))
}

/// `attn_flash.cm8` hands head dims 128 and 256 to `attn_flash_cm8`, and nothing else moves: with
/// it off, with cooperative matrices masked, or at another head dim, `attn_nc_fa` runs.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn attn_flash_cm8_dispatches_only_where_it_is_asked_and_verified() {
    const NAME: &str = "attn_flash_cm8_dispatches_only_where_it_is_asked_and_verified";
    let on = [("attn_flash.cm8", "true")];
    let Some((_, tile)) = attention_kernels(&on, true, 128) else {
        return;
    };
    if !tile {
        infr_testkit::not_exercised(NAME, "no usable 8x8x16 f16 cooperative matrix");
        return;
    }
    let cases: [(Pins, bool, usize, bool); 6] = [
        (&on, true, 128, true),
        (&on, true, 256, true),
        (&on, true, 64, false),
        (&on, false, 128, false),
        (&[], true, 128, false),
        (&[], true, 256, false),
    ];
    for (tune, coopmat, hd, matrix) in cases {
        let (built, _) = attention_kernels(tune, coopmat, hd).expect("the same device");
        let ran = |stem: &str| built.iter().any(|k| k.starts_with(stem));
        let what = format!("{tune:?} coopmat {coopmat} hd {hd}: {built:?}");
        assert_eq!(ran("attn_flash_cm8"), matrix, "{what}");
        assert_eq!(ran("attn_nc_fa"), !matrix, "{what}");
    }
}

/// A driver that lays the probe out right and still refuses one of the kernel's own pipelines keeps
/// that head dim on `attn_nc_fa`: the forward runs, the other head dim is not affected, and the
/// refused build is tried once, not once an op.
#[test]
#[ignore = "requires a Vulkan GPU"]
fn a_refused_cm8_pipeline_leaves_the_prefill_on_attn_nc_fa() {
    const NAME: &str = "a_refused_cm8_pipeline_leaves_the_prefill_on_attn_nc_fa";
    let mut cfg = crate::test_config();
    cfg.kernels.vulkan.tune.pin("attn_flash.cm8", "true");
    let made = VulkanBackend::new_with(std::sync::Arc::new(cfg));
    let Some(be_) = infr_testkit::gpu_or_skip_noted(made) else {
        return;
    };
    if !be_.tuning().flash_cm8 {
        infr_testkit::not_exercised(NAME, "no usable 8x8x16 f16 cooperative matrix");
        return;
    }
    let (nh, nkv) = (8usize, 2usize);
    let gqa = crate::kernels::attn_gqa_heads(be_.tuning().attn_nc_fa_gqa_heads, nh, nkv);
    let (refused, ..) = crate::kernels::attn_flash_cm8_spv(128, gqa).expect("a build");
    crate::TEST_KERNEL_FAILED_BUILDS.with(|n| n.set(0));
    crate::TEST_KERNEL_FAIL.with(|k| k.set(Some(refused)));
    let takes = [128, 128, 256].map(|hd| be_.attn_cm8_takes(nh, nkv, hd));
    let outs = [128, 128, 256].map(|hd| run_prefill(&be_, hd));
    crate::TEST_KERNEL_FAIL.with(|k| k.set(None));
    let builds = crate::TEST_KERNEL_FAILED_BUILDS.with(std::cell::Cell::get);
    assert_eq!(takes, [false, false, true]);
    assert_eq!(builds, 1, "a refused build is tried once");
    assert!(outs.iter().flatten().all(|x| x.is_finite()));
    let built = be_.built_kernel_names();
    let ran = |stem: &str| built.iter().any(|k| k.starts_with(stem));
    assert!(
        ran("attn_nc_fa_hd128") && !ran("attn_flash_cm8_hd128"),
        "{built:?}"
    );
    assert!(
        ran("attn_flash_cm8_hd256") && !ran("attn_nc_fa_hd256"),
        "{built:?}"
    );
}
