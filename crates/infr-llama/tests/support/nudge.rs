//! Probe, not for merging: does a nudge of the cached K and V move the `q8_0` reference as far as
//! Metal's wide RMSNorm moved gemma-3-1b? CPU only.

use super::forced;
use infr_llama::EngineConfig;
use infr_llama::seam::{ForcedLogits, ForcedOn};
use infr_llama::tolerance::gate::kv_types;

/// Prompt index, Metal's f16-cache mean prefill KL before and after, its `q8_0` one before and after.
const METAL: [(usize, f64, f64, f64, f64); 2] = [
    (1, 9.8183e-5, 1.7169e-4, 2.6161e-3, 1.1950e-2),
    (0, 4.2175e-6, 4.6197e-6, 6.3021e-4, 2.6326e-4),
];
const DRAWS: u32 = 8;

#[test]
#[ignore = "probe"]
fn gemma_q8_nudge() {
    const TRIAL: f64 = 1e-4;
    let key = "gemma3-1b";
    let case = forced::open_case(key).unwrap();
    let ref_case = forced::reference_case(&case);
    let reference = forced::reference_with_cache(&ref_case, None);
    for (i, f16_before, f16_after, q8_before, q8_after) in METAL {
        let r = &reference.runs[i];
        let head = case.head(&case.prompts[i]);
        let len = case.prompts[i].len();
        let run = |kv: &str, nudge: f64, salt: u32| {
            // SAFETY: a probe; this test runs alone and nothing else reads the environment now.
            unsafe {
                std::env::set_var("INFR_PROBE_NUDGE", format!("{nudge:e}"));
                std::env::set_var("INFR_PROBE_SALT", salt.to_string());
            }
            let edit = |c: &mut EngineConfig| kv_types(c, kv, kv);
            forced::forced_with(&ref_case.model, ForcedOn::CpuReference, edit, head, r)
        };
        let prefill = |a: &ForcedLogits, b: &ForcedLogits| forced::score(a, b, 0.0, 0.0).prefill.kl.mean();
        let still32 = run("f32", 0.0, 0);
        let still8 = run("q8_0", 0.0, 0);
        assert_eq!(prefill(&still8, &run("q8_0", 0.0, 3)), 0.0, "no nudge, no move");
        println!("{}", forced::line(&format!("len={len} pair=format-cost"), &forced::score(&still32, &still8, 0.0, 0.0)));
        let draws = |kv: &str, a: f64| -> f64 {
            (1..=DRAWS).map(|s| prefill(&still32, &run(kv, a, s))).sum::<f64>() / f64::from(DRAWS)
        };
        let trial = draws("f32", TRIAL);
        // KL grows with the square of a small change.
        let sized = |target: f64| TRIAL * (target / trial).sqrt();
        println!("CAL len={len} f32 trial {TRIAL:.1e} mean {trial:.4e}");
        for (name, a, target) in [
            ("last-bit", 1e-7, None),
            ("1e-6", 1e-6, None),
            ("before", sized(f16_before), Some(f16_before)),
            ("after", sized(f16_after), Some(f16_after)),
        ] {
            if let Some(t) = target {
                println!("CAL len={len} {name} nudge {a:.3e}: f32 mean {:.4e}, wanted {t:.4e}", draws("f32", a));
            }
            let mut sum = 0.0;
            for s in 1..=DRAWS {
                let score = forced::score(&still8, &run("q8_0", a, s), 0.0, 0.0);
                sum += score.prefill.kl.mean();
                println!("{}", forced::line(&format!("len={len} pair=nudge-{name} a={a:.3e} draw={s}"), &score));
            }
            let mean = sum / f64::from(DRAWS);
            println!("SUM len={len} {name} a={a:.3e} q8 mean {mean:.4e}; metal before {q8_before:.4e} after {q8_after:.4e}; share of after {:.2}", mean / q8_after);
        }
    }
}
