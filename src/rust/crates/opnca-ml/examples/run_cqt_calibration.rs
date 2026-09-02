//! Runs the C-QTc synthetic-ground-truth calibration/coverage assessment
//! (`opnca_ml::cqt::calibration`) across its full scenario matrix and writes
//! `validation/ml/cqt/calibration_assessment.json` (the pinned schema-versioned report)
//! and `validation/ml/cqt/README.md` (a human-readable summary generated directly from
//! that same report — no hand-narrated numbers that could drift from the JSON).

use std::fs;
use std::path::PathBuf;

use opnca_ml::cqt::calibration::{run_cqt_calibration, CqtCalibrationConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# C-QTc Calibration/Coverage Assessment\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/ml/cqt");
    fs::create_dir_all(&out_dir)?;

    let config = CqtCalibrationConfig::default();
    let report =
        run_cqt_calibration(&config).map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let json_path = out_dir.join("calibration_assessment.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let readme_path = out_dir.join("README.md");
    fs::write(&readme_path, render_readme(&report))?;
    println!("Wrote {}", readme_path.display());

    for scenario in &report.scenarios {
        println!(
            "{:<28} coverage={:>6.1}%  decision_accuracy={:>6.1}%  type_i={}  power={}",
            scenario.label,
            scenario.ci_coverage_rate * 100.0,
            scenario.decision_accuracy * 100.0,
            scenario
                .type_i_error_rate
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "-".to_string()),
            scenario
                .power
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "-".to_string()),
        );
    }

    Ok(())
}

fn render_readme(report: &opnca_ml::cqt::calibration::CqtCalibrationReport) -> String {
    let nominal_ci_pct = (1.0 - report.config.alpha) * 100.0;
    let mut out = String::new();
    out.push_str("# C-QTc linear mixed-effects model calibration/coverage assessment\n\n");
    out.push_str(
        "`calibration_assessment.json` is the fixed-seed output of \
         `cargo run -p opnca-ml --example run_cqt_calibration --release`.\n\n",
    );
    out.push_str(&format!(
        "Synthetic-ground-truth cohorts are generated from a known true \
         intercept/slope/variance-component \
         random-intercept model, fit through the real production `fit_cqt_model`/\
         `predict_delta_delta_qtc` path, and coverage/decision-accuracy are computed \
         against the *known* truth (never the noisy simulated observations). Seed \
         {seed}, {n_subjects} subjects/cohort, {n_replications} replications/scenario, \
         nominal {nominal_ci_pct:.0}% CI (alpha={alpha}), evaluated at cmax={cmax}.\n\n\
         The 16-scenario matrix crosses sampling density (sparse: 3 concentration \
         levels; dense: 6), between-subject variance (`sigma_between` 1.0 vs. 4.0), and \
         true-effect regime (null; near-threshold, ~9.5ms at Cmax; clearly-safe, ~3ms; \
         clearly-unsafe, ~20ms). See `crates/opnca-ml/src/cqt/calibration.rs` for the \
         exact implementation and this report's own `assumptions`/`coverage_definition` \
         fields for the full caveats — in particular, this assessment calibrates the \
         base random-intercept-only model only; the random-slope EM path and the \
         categorical-time-covariate path are not separately covered by a scenario-matrix \
         sweep (documented follow-up gap; both have their own parameter-recovery unit \
         tests instead).\n\n",
        seed = report.config.seed,
        n_subjects = report.config.n_subjects,
        n_replications = report.config.n_replications,
        nominal_ci_pct = nominal_ci_pct,
        alpha = report.config.alpha,
        cmax = report.config.cmax,
    ));

    out.push_str(&format!(
        "## Results (seed {}, {} subjects, {} replications/scenario)\n\n",
        report.config.seed, report.config.n_subjects, report.config.n_replications
    ));
    out.push_str(&format!(
        "Nominal CI coverage target: {nominal_ci_pct:.0}%.\n\n"
    ));
    out.push_str(
        "| Scenario | True ΔΔQTc@Cmax (ms) | True label | CI coverage | Decision accuracy | Type I error | Power | Fit failures |\n",
    );
    out.push_str("|---|---:|---|---:|---:|---:|---:|---:|\n");
    for s in &report.scenarios {
        out.push_str(&format!(
            "| {label} | {truth:.2} | {label_kind} | {cov:.1}% | {acc:.1}% | {t1} | {pw} | {fail} |\n",
            label = s.label,
            truth = s.true_mean_delta_delta_qtc_at_cmax,
            label_kind = if s.true_label_negative {
                "negative (safe)"
            } else {
                "positive (unsafe)"
            },
            cov = s.ci_coverage_rate * 100.0,
            acc = s.decision_accuracy * 100.0,
            t1 = s
                .type_i_error_rate
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "-".to_string()),
            pw = s
                .power
                .map(|v| format!("{:.1}%", v * 100.0))
                .unwrap_or_else(|| "-".to_string()),
            fail = s.n_fit_failures,
        ));
    }

    out.push('\n');
    out.push_str("## Assumptions\n\n");
    for a in &report.assumptions {
        out.push_str(&format!("- {a}\n"));
    }
    out.push('\n');
    out.push_str("## Coverage definition\n\n");
    out.push_str(&report.coverage_definition);
    out.push('\n');

    out
}
