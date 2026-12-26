//! Metal against the CPU reference: a measurement. The tolerance table has no Metal rows, so
//! nothing here is held to a bound.

use super::forced;
use infr_llama::EngineConfig;
use infr_llama::seam::{ForcedLogits, ForcedOn};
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

/// One scaled weight tensor must move Metal's distance from the CPU reference far above what the
/// unmodified model shows, or the measurement could not tell a wrong kernel from a right one.
#[test]
#[ignore = "requires a Metal GPU"]
fn a_scaled_weight_moves_metal_away_from_the_reference() {
    const TENSOR: &str = "blk.1.ffn_down.weight";
    let clean = forced::open_case("synthetic-f32").expect("synthetic model");
    let scaled =
        forced::open_case_scaled("synthetic-f32", Some((TENSOR, 1.02))).expect("synthetic model");
    let reference = forced::reference(&clean);
    let r = &reference.runs[0];
    // The reference's KV format, named so that no other default can part the two.
    let f16 = |c: &mut EngineConfig| kv_types(c, "f16", "f16");
    let on_metal = |case: &forced::Case| forced::forced(&case.model, ForcedOn::Metal, f16, r);
    let right = on_metal(&clean);
    assert!(!right.kernels.is_empty(), "the run names no kernel");
    let (right, wrong) = (worst_kl(r, &right), worst_kl(r, &on_metal(&scaled)));
    assert!(
        wrong.0 > 100.0 * right.0 && wrong.1 > 100.0 * right.1,
        "KL max and mean: {right:?} clean, {wrong:?} with {TENSOR} scaled"
    );
}

/// Probe: is Metal's `q8_0` distance rounding? An f32 cache keeps a nudge as it is, so the nudge
/// that moves the f32 reference as far from itself as Metal's f32 run is from it measures Metal's
/// own arithmetic. The same nudge is then given to the `q8_0` reference, both ways.
///
/// The rule, set before the run: a cell (model, prompt, phase) is explained when the mean of the
/// two directions' mean KL is at least half of Metal's.
#[test]
#[ignore = "probe"]
fn calibrated_nudge() {
    const TRIAL: f64 = 1e-4;
    let depth = forced::parse_tol_depth(forced::env_tol_depth_raw().as_deref()).unwrap();
    for key in std::env::var("INFR_TOL_MODELS").unwrap().split(',') {
        let case = match depth {
            Some(d) => forced::open_deep_case(key, d),
            None => forced::open_case(key),
        }
        .unwrap();
        let ref_case = forced::reference_case(&case);
        let reference = forced::reference_with_cache(&ref_case, None);
        for (i, r) in reference.runs.iter().enumerate() {
            let head = case.head(&case.prompts[i]);
            let run = |on, kv: &str, nudge: f64| {
                // SAFETY: a probe; this test runs alone and nothing else reads the environment now.
                unsafe { std::env::set_var("INFR_PROBE_NUDGE", format!("{nudge:e}")) };
                let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
                forced::forced_with(&ref_case.model, on, edit, head, r)
            };
            let means = |against: &ForcedLogits, got: &ForcedLogits| {
                let s = forced::score(against, got, 0.0, 0.0);
                [s.prefill.kl.mean(), s.decode.kl.mean()]
            };
            let (cpu, metal) = (ForcedOn::CpuReference, ForcedOn::Metal);
            let still32 = run(cpu, "f32", 0.0);
            let still8 = run(cpu, "q8_0", 0.0);
            let metal32 = means(&still32, &run(metal, "f32", 0.0));
            let metal8 = means(&still8, &run(metal, "q8_0", 0.0));
            let trial = means(&still32, &run(cpu, "f32", TRIAL));
            for (p, phase) in ["prefill", "decode"].into_iter().enumerate() {
                // KL grows with the square of a small change.
                let nudge = TRIAL * (metal32[p] / trial[p]).sqrt();
                let check = means(&still32, &run(cpu, "f32", nudge))[p];
                let up = means(&still8, &run(cpu, "q8_0", nudge))[p];
                let down = means(&still8, &run(cpu, "q8_0", -nudge))[p];
                let share = (up + down) / 2.0 / metal8[p];
                println!(
                    "CAL {key} len={} {phase}: f32 metal {:.2e}, nudged by {nudge:.1e} {check:.2e}; q8_0 metal {:.2e}, nudged {up:.2e} and {down:.2e}, share {share:.2} {}",
                    case.prompts[i].len(),
                    metal32[p],
                    metal8[p],
                    if share >= 0.5 {
                        "explained"
                    } else {
                        "NOT EXPLAINED"
                    }
                );
            }
        }
    }
}

/// Probe, on every prompt of the models in `INFR_TOL_MODELS` (`INFR_TOL_DEPTH`: the deep case):
/// what a `q8_0` cache costs the reference, how far a nudge of each value moves that reference,
/// and Metal and the production CPU against it.
#[test]
#[ignore = "probe"]
fn q8_cache_cost_and_nudge() {
    let depth = forced::parse_tol_depth(forced::env_tol_depth_raw().as_deref()).unwrap();
    for key in std::env::var("INFR_TOL_MODELS").unwrap().split(',') {
        let case = match depth {
            Some(d) => forced::open_deep_case(key, d),
            None => forced::open_case(key),
        }
        .unwrap();
        let ref_case = forced::reference_case(&case);
        let reference = forced::reference_with_cache(&ref_case, None);
        for (i, r) in reference.runs.iter().enumerate() {
            let head = case.head(&case.prompts[i]);
            let run = |on, kv: &str, nudge: &str| {
                // SAFETY: a probe; this test runs alone and nothing else reads the environment now.
                unsafe { std::env::set_var("INFR_PROBE_NUDGE", nudge) };
                let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
                forced::forced_with(&ref_case.model, on, edit, head, r)
            };
            let print = |name: &str, against: &ForcedLogits, got: &ForcedLogits| {
                let tag = format!(
                    "model={key} prompt={i} len={} pair={name}",
                    case.prompts[i].len()
                );
                println!(
                    "{}",
                    forced::line(&tag, &forced::score(against, got, 0.0, 0.0))
                );
            };
            let q8 = run(ForcedOn::CpuReference, "q8_0", "0");
            print("format-cost", r, &q8);
            print(
                "nudge-up",
                &q8,
                &run(ForcedOn::CpuReference, "q8_0", "1e-6"),
            );
            print(
                "nudge-down",
                &q8,
                &run(ForcedOn::CpuReference, "q8_0", "-1e-6"),
            );
            print("metal-f16", r, &run(ForcedOn::Metal, "f16", "0"));
            print("metal-q8", &q8, &run(ForcedOn::Metal, "q8_0", "0"));
            print("production-cpu-q8", &q8, &run(ForcedOn::Cpu, "q8_0", "0"));
        }
    }
}

/// Probe: the two words of the near tie, on the prompt of `metal_kv_scratch_paths_are_coherent`
/// rendered for 4 July 2026.
#[test]
#[ignore = "probe"]
fn near_tie_of_4_july() {
    let path = infr_hub::test_support::cached_file(
        "unsloth/Llama-3.2-1B-Instruct-GGUF",
        "Llama-3.2-1B-Instruct-Q8_0.gguf",
    )
    .unwrap();
    let ec = forced::reference_engine_config(forced::env_rope());
    let model = infr_llama::SeamModel::load_with(&path, None, std::sync::Arc::new(ec)).unwrap();
    let text =
        "Explain how a CPU instruction pipeline works and list its common hazards. ".repeat(6);
    let date = std::time::UNIX_EPOCH + std::time::Duration::from_secs(1_783_166_400);
    let ids = model
        .encode(&model.render_chat_at(&text, Some(date)).unwrap())
        .unwrap();
    let said = model.encode("I can").unwrap();
    let said = &said[said.len() - 2..];
    let word = |w: &str| *model.encode(w).unwrap().last().unwrap() as usize;
    let (explain, provide) = (word(" explain"), word(" provide"));
    for (name, on, kv) in [
        ("reference", ForcedOn::CpuReference, "f16"),
        ("reference", ForcedOn::CpuReference, "q8_0"),
        ("metal", ForcedOn::Metal, "f16"),
        ("metal", ForcedOn::Metal, "q8_0"),
    ] {
        let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
        let head = infr_llama::seam::PrefillHead::All;
        let mut greedy = Vec::new();
        let run = model
            .forced_logits(on, edit, &ids, 3, head, None, |step, row| {
                let best = (0..row.len())
                    .max_by(|&a, &b| row[a].total_cmp(&row[b]))
                    .unwrap();
                greedy.push(best as u32);
                said.get(step).copied().unwrap_or_default()
            })
            .unwrap();
        let at = run
            .positions
            .iter()
            .position(|&p| p == ids.len() + 1)
            .unwrap();
        let row = &run.logits[at * run.vocab..(at + 1) * run.vocab];
        let best = (0..row.len())
            .max_by(|&a, &b| row[a].total_cmp(&row[b]))
            .unwrap();
        println!(
            "TIE {name} kv={kv} prompt={} greedy_so_far={greedy:?} fed={said:?} explain-provide={:.4} best={best} explain={explain} provide={provide}",
            ids.len(),
            row[explain] - row[provide]
        );
    }
}
