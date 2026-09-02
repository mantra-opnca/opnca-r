//! Runs the metabolite-ratio/MIST and unbound-exposure synthetic-ground-truth
//! calibration/coverage assessment (`opnca_ml::metabolite::calibration`) and writes
//! `validation/ml/metabolite/calibration_assessment.json` (the pinned schema-versioned
//! report) and `validation/ml/metabolite/README.md` (a human-readable summary generated
//! directly from that same report — no hand-narrated numbers that could drift from the
//! JSON).

use std::fs;
use std::path::PathBuf;

use opnca_ml::metabolite::calibration::{
    run_metabolite_calibration, MetaboliteCalibrationConfig, MetaboliteCalibrationReport,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# Metabolite/Unbound Calibration/Coverage Assessment\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/ml/metabolite");
    fs::create_dir_all(&out_dir)?;

    let config = MetaboliteCalibrationConfig {
        n_replications: 1000,
        ..MetaboliteCalibrationConfig::default()
    };
    let report = run_metabolite_calibration(&config)
        .map_err(|e| -> Box<dyn std::error::Error> { e.into() })?;

    let json_path = out_dir.join("calibration_assessment.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let readme_path = out_dir.join("README.md");
    fs::write(&readme_path, render_readme(&report))?;
    println!("Wrote {}", readme_path.display());

    println!("\n## MPR/MIST scenarios");
    for s in &report.mpr_scenarios {
        println!(
            "{:<32} bias={:>+8.4} coverage={:>6.1}% mist_error_rate={:>6.1}%",
            s.label,
            s.mpr_bias,
            s.mpr_ci_coverage_rate * 100.0,
            s.mist_decision_error_rate * 100.0
        );
    }
    println!("\n## Linear fu scenarios");
    for s in &report.linear_fu_scenarios {
        println!(
            "{:<32} bias={:>+8.4} coverage={:>6.1}%",
            s.label,
            s.auc_bias,
            s.auc_ci_coverage_rate * 100.0
        );
    }
    println!("\n## Saturable-binding scenarios");
    for s in &report.saturable_scenarios {
        println!(
            "{:<32} bias={:>+8.4} coverage={:>6.1}%",
            s.label,
            s.auc_bias,
            s.auc_ci_coverage_rate * 100.0
        );
    }
    println!(
        "\nSaturable misspecification: mean bias {:+.2}% (range {:.2}% to {:.2}%), n={}",
        report.saturable_misspecification.mean_bias_pct,
        report.saturable_misspecification.min_bias_pct,
        report.saturable_misspecification.max_bias_pct,
        report.saturable_misspecification.n_replications,
    );

    Ok(())
}

fn render_readme(report: &MetaboliteCalibrationReport) -> String {
    let mut out = String::new();
    out.push_str("# Metabolite/Unbound calibration/coverage assessment\n\n");
    out.push_str(
        "`calibration_assessment.json` is the fixed-seed output of \
         `cargo run -p opnca-ml --example run_metabolite_calibration --release`.\n\n",
    );
    out.push_str(&format!(
        "Synthetic-ground-truth data are generated from known true parameters and \
         evaluated through the real \
         production estimators (`compute_metabolite_ratios`, \
         `evaluate_mist_disproportionate_metabolite`, \
         `compute_constant_unbound_exposure_with_uncertainty`, \
         `propagate_saturable_unbound_uncertainty`), and bias/coverage/error rates are \
         reported against the known truth. Seed {seed}, {n_replications} \
         replications/scenario. See \
         `crates/opnca-ml/src/metabolite/calibration.rs` for the exact implementation \
         and this report's own `assumptions` field for full caveats.\n\n",
        seed = report.config.seed,
        n_replications = report.config.n_replications,
    ));

    out.push_str("## 1. Metabolite-to-parent ratio (MPR) and ICH M3(R2)/FDA-MIST disproportionate-metabolite flag\n\n");
    out.push_str(
        "| Scenario | True MPR | True fraction | True disproportionate | MPR bias | MPR CI coverage | MIST decision error rate |\n",
    );
    out.push_str("|---|---:|---:|---|---:|---:|---:|\n");
    for s in &report.mpr_scenarios {
        out.push_str(&format!(
            "| {label} | {mpr:.3} | {frac:.3} | {disp} | {bias:+.4} | {cov:.1}% | {err:.1}% |\n",
            label = s.label,
            mpr = s.true_mpr,
            frac = s.true_metabolite_fraction,
            disp = if s.true_is_disproportionate {
                "yes"
            } else {
                "no"
            },
            bias = s.mpr_bias,
            cov = s.mpr_ci_coverage_rate * 100.0,
            err = s.mist_decision_error_rate * 100.0,
        ));
    }

    out.push_str("\n## 2a. Linear (constant) fu unbound exposure\n\n");
    out.push_str("| Scenario | AUC_u bias | AUC_u CI coverage |\n");
    out.push_str("|---|---:|---:|\n");
    for s in &report.linear_fu_scenarios {
        out.push_str(&format!(
            "| {label} | {bias:+.4} | {cov:.1}% |\n",
            label = s.label,
            bias = s.auc_bias,
            cov = s.auc_ci_coverage_rate * 100.0,
        ));
    }

    out.push_str("\n## 2b. Saturable (Langmuir Kd/Bmax) unbound exposure\n\n");
    out.push_str("| Scenario | AUC_u bias | AUC_u CI coverage |\n");
    out.push_str("|---|---:|---:|\n");
    for s in &report.saturable_scenarios {
        out.push_str(&format!(
            "| {label} | {bias:+.4} | {cov:.1}% |\n",
            label = s.label,
            bias = s.auc_bias,
            cov = s.auc_ci_coverage_rate * 100.0,
        ));
    }

    out.push_str(
        "\n## 2c. Saturable-binding misspecification: naive Cmax-representative constant fu vs. full saturable integration\n\n",
    );
    out.push_str(&format!(
        "Across {n} randomized one-compartment Bateman profiles under one fixed, \
         meaningfully saturating Langmuir binding relationship (Kd=10, Bmax=50), \
         approximating unbound exposure with a single fu measured at Cmax (a common \
         real-world simplification) produced a mean bias of **{mean:+.2}%** in AUC_u \
         relative to full saturable integration truth (range {min:.2}% to {max:.2}%).\n\n",
        n = report.saturable_misspecification.n_replications,
        mean = report.saturable_misspecification.mean_bias_pct,
        min = report.saturable_misspecification.min_bias_pct,
        max = report.saturable_misspecification.max_bias_pct,
    ));

    out.push_str("## Assumptions\n\n");
    for a in &report.assumptions {
        out.push_str(&format!("- {a}\n"));
    }
    out.push('\n');

    out
}
