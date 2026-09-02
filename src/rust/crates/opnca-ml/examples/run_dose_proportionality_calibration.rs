//! Runs the dose-proportionality synthetic-ground-truth calibration/coverage
//! assessment (`opnca_ml::dose_proportionality::calibration`) across its full scenario
//! matrix and writes `validation/ml/dose_proportionality/calibration_assessment.json`
//! (the pinned schema-versioned report) and `validation/ml/dose_proportionality/README.md`
//! (a human-readable summary generated directly from that same report — no
//! hand-narrated numbers that could drift from the JSON).

use std::fs;
use std::path::PathBuf;

use opnca_ml::dose_proportionality::calibration::{
    run_dose_proportionality_calibration, DoseProportionalityCalibrationConfig,
    DoseProportionalityCalibrationReport,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# Dose Proportionality Calibration/Coverage Assessment\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/ml/dose_proportionality");
    fs::create_dir_all(&out_dir)?;

    let config = DoseProportionalityCalibrationConfig::default();
    let report: DoseProportionalityCalibrationReport =
        run_dose_proportionality_calibration(&config)?;

    let json_path = out_dir.join("calibration_assessment.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let readme_path = out_dir.join("README.md");
    fs::write(&readme_path, render_readme(&report))?;
    println!("Wrote {}", readme_path.display());

    for s in &report.proportionality_scenarios {
        println!(
            "{:<40} beta_cov={:>6.1}%  strict_rate={:>6.1}% (within={})  liberal_rate={:>6.1}% (within={})",
            s.label,
            s.beta_coverage.coverage_rate * 100.0,
            s.strict_bounds.declared_proportional_rate * 100.0,
            s.strict_bounds.true_beta_within_bounds,
            s.liberal_bounds.declared_proportional_rate * 100.0,
            s.liberal_bounds.true_beta_within_bounds,
        );
    }
    for s in &report.lack_of_fit_scenarios {
        println!(
            "{:<40} rejection_rate={:>6.1}%  n={} undefined={}",
            s.label,
            s.rejection_rate * 100.0,
            s.n_replications,
            s.n_undefined
        );
    }

    Ok(())
}

fn render_readme(report: &DoseProportionalityCalibrationReport) -> String {
    let mut out = String::new();
    out.push_str("# Dose proportionality (power model) calibration/coverage assessment\n\n");
    out.push_str(
        "`calibration_assessment.json` is the fixed-seed output of \
         `cargo run -p opnca-ml --example run_dose_proportionality_calibration --release`.\n\n",
    );
    out.push_str(&format!(
        "Synthetic-ground-truth cohorts are generated from a known true power-model alpha/beta (or, \
         for the lack-of-fit scenarios, a known Michaelis-Menten saturable curve), fit \
         through the real production `fit_power_model`/`evaluate_dose_proportionality`/\
         `test_power_model_lack_of_fit` path, and coverage/error rates are computed \
         against the *known* truth. Seed {seed}, {n_replications} replications/scenario. \
         See `crates/opnca-ml/src/dose_proportionality/calibration.rs` for the exact \
         implementation and this report's own `assumptions` field for the full caveats.\n\n",
        seed = report.config.seed,
        n_replications = report.config.n_replications,
    ));

    out.push_str("## Proportionality scenarios: beta CI coverage and decision error rates\n\n");
    out.push_str(
        "`declared_proportional_rate` is a **power** estimate (higher is better) when \
         `true_beta_within_bounds=true`, and a **Type I error / false-positive-rate** \
         estimate (lower is better) when `true_beta_within_bounds=false` — determined \
         directly from each preset's bounds formula against the scenario's known true \
         beta, not hand-labeled per scenario.\n\n",
    );
    out.push_str(
        "| Scenario | True beta | Beta CI coverage (nominal) | Strict: within bounds? | Strict declared-proportional rate | Liberal: within bounds? | Liberal declared-proportional rate |\n",
    );
    out.push_str("|---|---:|---:|:---:|---:|:---:|---:|\n");
    for s in &report.proportionality_scenarios {
        out.push_str(&format!(
            "| {label} | {beta:.3} | {cov:.1}% ({nominal:.0}%) | {sw} | {sr:.1}% | {lw} | {lr:.1}% |\n",
            label = s.label,
            beta = s.true_beta,
            cov = s.beta_coverage.coverage_rate * 100.0,
            nominal = s.beta_coverage.nominal_probability * 100.0,
            sw = s.strict_bounds.true_beta_within_bounds,
            sr = s.strict_bounds.declared_proportional_rate * 100.0,
            lw = s.liberal_bounds.true_beta_within_bounds,
            lr = s.liberal_bounds.declared_proportional_rate * 100.0,
        ));
    }

    out.push_str("\n## Lack-of-fit scenarios\n\n");
    out.push_str(
        "`rejection_rate` is the fraction of replications where the pure-error F-test \
         flagged evidence against log-log linearity (`adequate_fit=false`). For the \
         power-law scenario this approximates the test's false-positive rate (should sit \
         near the configured `lack_of_fit_alpha`); for the Michaelis-Menten scenario it \
         approximates the test's power to detect genuine misspecification (higher is \
         better).\n\n",
    );
    out.push_str("| Scenario | Shape | Rejection rate | n | Undefined |\n");
    out.push_str("|---|---|---:|---:|---:|\n");
    for s in &report.lack_of_fit_scenarios {
        out.push_str(&format!(
            "| {label} | {shape} | {rate:.1}% | {n} | {undef} |\n",
            label = s.label,
            shape = s.shape_label,
            rate = s.rejection_rate * 100.0,
            n = s.n_replications,
            undef = s.n_undefined,
        ));
    }

    out.push('\n');
    out.push_str("## Assumptions\n\n");
    for a in &report.assumptions {
        out.push_str(&format!("- {a}\n"));
    }

    out
}
