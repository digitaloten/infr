//! Metal against the CPU reference: the gate, which holds it to the tolerance table's rows, and
//! the measurement, which holds it to none.

use super::forced::{self, hostroom};
use infr_llama::EngineConfig;
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::PathClass;
use infr_llama::tolerance::gate::kv_types;

/// The largest KL and largest mean KL of `test` from `reference` over the prefill and the decode
/// rows; the first rows are left out.
fn worst_kl(reference: &ForcedLogits, test: &ForcedLogits) -> (f64, f64) {
    let s = forced::score(reference, test, 0.0, 0.0);
    let (p, d) = (&s.prefill.kl, &s.decode.kl);
    (p.worst.value.max(d.worst.value), p.mean().max(d.mean()))
}

/// Whether a Metal run's attention read a `q8_0` KV cache; every kernel that does has `q8kv` in its
/// name.
fn reads_a_q8_cache(run: &ForcedLogits) -> bool {
    run.kernels.iter().any(|k| k.contains("q8kv"))
}

/// The gate on Metal ([`forced::gate_on`]): the f16 KV cache against the model's Float row, and
/// the `q8_0` one against its KvQ8 row where it has one. `room` says whether the host has the
/// memory for the case, which is Metal's memory too. Without it the case skips, or fails where
/// `INFR_TEST_REQUIRE_MODELS` requires models, so that a run which must check something cannot
/// pass without it.
fn gate(key: &str, room: impl FnOnce(&forced::Case) -> Result<(), String>) {
    forced::gate_on(key, ForcedOn::Metal, |case| {
        if let Err(why) = room(case) {
            assert!(
                !infr_testkit::RequireModels::from_env().fails_missing_required(),
                "{key} {why}, and INFR_TEST_REQUIRE_MODELS requires it"
            );
            infr_testkit::note_skip(&format!("{key} {why}"));
            return None;
        }
        Some("Metal".to_string())
    });
}

/// [`gate`] of a cached model.
fn gate_cached(key: &str) {
    gate(key, |case| hostroom::host_room(true, case.bytes));
}

/// [`gate`] of a model made on the spot, a load of a few megabytes, which asks for no room: the
/// rule's margin alone, a quarter of the host's memory, can be more than a Mac in use reports.
fn gate_synthetic(key: &str) {
    gate(key, |_| Ok(()));
}

#[test]
#[ignore = "requires a Metal GPU"]
fn metal_seam_tolerance_synthetic_f32() {
    gate_synthetic("synthetic-f32");
}

#[test]
#[ignore = "requires a Metal GPU"]
fn metal_seam_tolerance_synthetic_f16() {
    gate_synthetic("synthetic-f16");
}

#[test]
#[ignore = "needs Qwen3-0.6B Q4_K_M and a Metal GPU"]
fn metal_seam_tolerance_qwen3() {
    gate_cached("qwen3-0.6b");
}

#[test]
#[ignore = "needs Qwen3.5-0.8B Q4_K_M and a Metal GPU"]
fn metal_seam_tolerance_qwen35() {
    gate_cached("qwen35-0.8b");
}

/// The red path on Metal: the model with one weight tensor scaled, against the unmodified model's
/// CPU reference, must cross the Float row.
#[test]
#[ignore = "requires a Metal GPU"]
fn metal_seam_tolerance_goes_red_on_a_scaled_weight() {
    let _guard = forced::watchdog("the red-path case on Metal", forced::GATE_TIMEOUT);
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = open_scaled();
    let red = forced::evaluate(
        "synthetic-f32",
        &clean,
        &scaled,
        ForcedOn::Metal,
        &[("metal", PathClass::Float)],
    );
    eprintln!("the scaled model's failures:\n  {}", red.join("\n  "));
    assert!(
        red.iter().any(|f| f.contains("KL")),
        "the scaled model passed the gate on Metal: {red:?}"
    );
}

/// Metal with an f16 and with a `q8_0` KV cache against the CPU reference with the same cache, on
/// the models named in `INFR_TOL_MODELS` (keys of [`forced::MODELS`] and the synthetic models),
/// printed as `measure_gpu_tolerance` prints Vulkan's, with the kernels each run dispatched.
/// `INFR_TOL_DEPTH` scores the tail of a prompt of that many tokens instead, once the host has the
/// memory for it. A model whose cache rows do not fit `q8_0`'s blocks keeps an f16 cache on both
/// sides, so its `q8_0` line is skipped.
#[test]
#[ignore = "measurement: needs cached models and a Metal GPU"]
fn measure_metal_tolerance() {
    let Ok(keys) = std::env::var("INFR_TOL_MODELS") else {
        eprintln!("skip: INFR_TOL_MODELS unset");
        return;
    };
    let depth = forced::parse_tol_depth(forced::env_tol_depth_raw().as_deref())
        .unwrap_or_else(|e| panic!("{e}"));
    for key in keys.split(',') {
        let opened = match depth {
            Some(d) => forced::open_deep_case(key, d),
            None => forced::open_case(key),
        };
        let Some(case) = forced::required_case(opened, key) else {
            continue;
        };
        // Metal's memory is the host's.
        if depth.is_some() && !forced::deep_host_fits(key, &case, true) {
            continue;
        }
        let ref_case = forced::reference_case(&case);
        let reference = forced::reference_with_cache(&ref_case, forced::ref_cache());
        for (i, r) in reference.runs.iter().enumerate() {
            let head = case.head(&case.prompts[i]);
            // `r` has an f16 cache: `reference_case` takes the shipped defaults, not the
            // environment's KV formats.
            for (name, kv, reference_kv) in [
                ("metal", "f16", None),
                ("metal-kv-q8", "q8_0", Some(("q8_0", "q8_0"))),
            ] {
                let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
                let m = forced::forced_with(&case.model, ForcedOn::Metal, edit, head, r);
                assert!(
                    !m.kernels.is_empty(),
                    "{key} {name}: the run names no kernel"
                );
                let tag = format!("model={key} prompt={i} len={}", case.prompts[i].len());
                if reference_kv.is_some() && !reads_a_q8_cache(&m) {
                    eprintln!("skip: {tag} pair={name}: the run kept an f16 KV cache");
                    continue;
                }
                let (same_kv, ..) = forced::measure_kv_reference(&reference, r, reference_kv);
                let score = forced::score(same_kv.as_ref().unwrap_or(r), &m, 0.0, 0.0);
                println!(
                    "{}",
                    forced::line(&format!("{tag} pair={name}-ref"), &score)
                );
                println!("KERNELS {tag} pair={name} {:?}", m.kernels);
            }
        }
    }
}

/// How much farther the scaled model must be from the reference than the clean one, in the largest
/// and in the mean KL (measured: about 1,350 and 2,430 times).
const SCALED_KL_FACTOR: f64 = 100.0;

/// One scaled weight tensor must move Metal's distance from the CPU reference far above what the
/// unmodified model shows, or the measurement could not tell a wrong kernel from a right one.
#[test]
#[ignore = "requires a Metal GPU"]
fn a_scaled_weight_moves_metal_away_from_the_reference() {
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled = open_scaled();
    let reference = forced::reference(&clean);
    let r = &reference.runs[0];
    // The reference's KV format, named so that no other default can part the two.
    let f16 = |c: &mut EngineConfig| kv_types(c, "f16", "f16");
    let on_metal = |case: &forced::Case| forced::forced(&case.model, ForcedOn::Metal, f16, r);
    let clean_run = on_metal(&clean);
    assert!(!clean_run.kernels.is_empty(), "the run names no kernel");
    let (clean_kl, scaled_kl) = (worst_kl(r, &clean_run), worst_kl(r, &on_metal(&scaled)));
    println!("KL max and mean: {clean_kl:?} clean, {scaled_kl:?} scaled");
    assert!(
        scaled_kl.0 > SCALED_KL_FACTOR * clean_kl.0 && scaled_kl.1 > SCALED_KL_FACTOR * clean_kl.1,
        "KL max and mean: {clean_kl:?} clean, {scaled_kl:?} scaled"
    );
}

/// The synthetic model with the weight tensor scaled that the Vulkan red path scales.
fn open_scaled() -> forced::Case {
    forced::open_case_scaled("synthetic-f32", Some((super::RED_TENSOR, super::RED_SCALE)))
        .expect("synthetic model")
}
