//! Generates `validation/research/dose_proportionality/dose_proportionality_report.json`
//! and `dose_proportionality_cohort_results.csv` from the real production
//! `fit_power_model`/`evaluate_dose_proportionality`/`evaluate_dose_curvature`/
//! `test_power_model_lack_of_fit` path (via `compile_dose_proportionality_csr_summary`),
//! replacing a prior version whose JSON "benchmarks" were hand-typed literals (e.g. a
//! fixed `p_value_slope_one: 0.992`, a CI built from `estimated_slope +/- 0.015` with
//! no standard-error computation behind it at all) never derived from any opnca or
//! independent computation — the same class of disconnected "validation" the C-QTc
//! artifact was found and fixed for earlier. `scripts/generate_research_validation_
//! artifacts.py`'s dose-proportionality section is a plotting-only consumer of this
//! file's output, matching that established C-QTc pattern.
//!
//! Three literal (non-random, deterministic) per-subject cohorts at doses
//! 5/10/25/50/100/200 mg, 6 subjects/dose, with small fixed multiplicative jitter
//! (cycled, not sampled) so no seed is needed and reruns are byte-identical.

use std::fs;
use std::path::PathBuf;

use opnca_ml::dose_proportionality::{
    compile_dose_proportionality_csr_summary, DoseObservation, DoseProportionalityCsrSummary,
    HummelCriteria,
};
use serde::Serialize;

const DOSES: [f64; 6] = [5.0, 10.0, 25.0, 50.0, 100.0, 200.0];
const SUBJECTS_PER_DOSE: usize = 6;

/// Deterministic (no RNG) multiplicative jitter, varying by both subject index and
/// dose tier so per-dose geometric means genuinely differ across tiers -- a fixed
/// per-subject cycle repeated identically at every dose would make every fit
/// suspiciously bit-exact, since a permutation of the same six multipliers has the
/// same geometric mean regardless of dose.
fn jitter(subject_index: usize, dose_index: usize) -> f64 {
    1.0 + 0.03 * ((subject_index as f64 * 7.0 + dose_index as f64 * 3.0 + 1.0).sin())
}

#[derive(Serialize)]
struct ScenarioOutput {
    true_beta: f64,
    observations: Vec<DoseObservation>,
    csr_summary: DoseProportionalityCsrSummary,
    liberal_decision: opnca_ml::dose_proportionality::DoseProportionalityDecision,
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    description: String,
    scenarios: std::collections::BTreeMap<String, ScenarioOutput>,
}

fn build_observations(scale: f64, exponent_fn: impl Fn(f64) -> f64) -> Vec<DoseObservation> {
    let mut obs = Vec::new();
    let mut subject_id = 0usize;
    for (dose_idx, &dose) in DOSES.iter().enumerate() {
        for s in 0..SUBJECTS_PER_DOSE {
            let mean = exponent_fn(dose) * scale;
            obs.push(DoseObservation {
                subject_id,
                dose,
                metric_value: mean * jitter(s, dose_idx),
            });
            subject_id += 1;
        }
    }
    obs
}

fn run_scenario(true_beta: f64, observations: Vec<DoseObservation>) -> ScenarioOutput {
    let strict = HummelCriteria::default();
    let liberal = HummelCriteria::liberal_exploratory();
    let csr_summary = compile_dose_proportionality_csr_summary(
        &observations,
        &strict,
        DOSES[0],
        DOSES[DOSES.len() - 1],
        0.08,
        0.05,
    )
    .expect("csr summary compiles");
    let liberal_decision = opnca_ml::dose_proportionality::evaluate_dose_proportionality(
        &csr_summary.power_model_fit,
        DOSES[0],
        DOSES[DOSES.len() - 1],
        &liberal,
    )
    .expect("liberal decision compiles");
    ScenarioOutput {
        true_beta,
        observations,
        csr_summary,
        liberal_decision,
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/research/dose_proportionality");
    fs::create_dir_all(&out_dir)?;

    // Strictly proportional: true beta = 1.0.
    let prop_scale = 15.0;
    let proportional = build_observations(prop_scale, |d| d);

    // Sub-proportional (saturable absorption): true beta = 0.70, anchored so the
    // dose-5 mean matches the proportional scenario's dose-5 mean for a fair overlay.
    let sub_scale = prop_scale * DOSES[0] / DOSES[0].powf(0.70);
    let sub_proportional = build_observations(sub_scale, |d| d.powf(0.70));

    // Michaelis-Menten-flavored saturable clearance onset above 25 mg: genuinely not
    // log-log linear, the intended target for the lack-of-fit test.
    let saturable = build_observations(prop_scale, |d| {
        let sat_factor = if d <= 25.0 {
            1.0
        } else {
            1.0 + 0.004 * (d - 25.0).powf(1.8)
        };
        d * sat_factor
    });

    let mut scenarios = std::collections::BTreeMap::new();
    scenarios.insert(
        "strictly_proportional".to_string(),
        run_scenario(1.0, proportional),
    );
    scenarios.insert(
        "sub_proportional".to_string(),
        run_scenario(0.70, sub_proportional),
    );
    scenarios.insert(
        "saturable_clearance_onset".to_string(),
        run_scenario(f64::NAN, saturable),
    );

    let report = Report {
        schema_version: 1,
        description: "Real fit_power_model/evaluate_dose_proportionality/evaluate_dose_curvature/test_power_model_lack_of_fit output (via compile_dose_proportionality_csr_summary) on three literal, deterministic (no RNG) synthetic dose cohorts -- illustrative single-dataset artifact, not implementation-equivalence validation (see validation/comparators/dose_proportionality/ for that) and not a repeated-sampling calibration (see validation/ml/dose_proportionality/ for that).".to_string(),
        scenarios,
    };

    let json_path = out_dir.join("dose_proportionality_report.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let mut csv =
        String::from("scenario,subject_id,dose_mg,metric_value,dose_normalized_metric_value\n");
    for (name, scenario) in &report.scenarios {
        for obs in &scenario.observations {
            csv.push_str(&format!(
                "{},{},{},{},{}\n",
                name,
                obs.subject_id,
                obs.dose,
                obs.metric_value,
                obs.metric_value / obs.dose
            ));
        }
    }
    let csv_path = out_dir.join("dose_proportionality_cohort_results.csv");
    fs::write(&csv_path, csv)?;
    println!("Wrote {}", csv_path.display());

    for (name, scenario) in &report.scenarios {
        println!(
            "{name}: beta={:.4} se={:.4} p_beta1={:.4e} proportional(strict)={} proportional(liberal)={}",
            scenario.csr_summary.power_model_fit.beta_slope,
            scenario.csr_summary.power_model_fit.se_beta,
            scenario.csr_summary.power_model_fit.p_value_slope_one,
            scenario.csr_summary.decision.is_dose_proportional,
            scenario.liberal_decision.is_dose_proportional,
        );
        if let Some(lof) = &scenario.csr_summary.lack_of_fit {
            println!(
                "  lack-of-fit: F={:.4} p={:.4e} adequate_fit={}",
                lof.f_statistic, lof.p_value, lof.adequate_fit
            );
        }
        println!(
            "  curvature ANOVA: F={:.4} p={:.4e} onset_dose_tier={:?}",
            scenario.csr_summary.curvature.anova_f_stat,
            scenario.csr_summary.curvature.anova_p_value,
            scenario.csr_summary.curvature.onset_dose_tier
        );
    }

    Ok(())
}
