//! Runs the sampling-design self-simulation NCA-recovery calibration study
//! (`opnca_ml::optimization::design_calibration`) across its full scenario matrix and
//! writes `validation/ml/sampling_design/calibration_assessment.json` (the pinned
//! schema-versioned report) and `validation/ml/sampling_design/README.md` (a
//! human-readable summary generated directly from that same report -- no
//! hand-narrated numbers that could drift from the JSON).

use std::fs;
use std::path::PathBuf;

use opnca_ml::{
    run_sampling_design_calibration, SamplingDesignCalibrationCell,
    SamplingDesignCalibrationConfig, SamplingDesignCalibrationReport,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# Sampling-Design Self-Simulation NCA-Recovery Calibration\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/ml/sampling_design");
    fs::create_dir_all(&out_dir)?;

    let config = SamplingDesignCalibrationConfig::default();
    let report: SamplingDesignCalibrationReport = run_sampling_design_calibration(&config)?;

    let json_path = out_dir.join("calibration_assessment.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let readme_path = out_dir.join("README.md");
    fs::write(&readme_path, render_readme(&report))?;
    println!("Wrote {}", readme_path.display());

    for cell in &report.cells {
        println!(
            "{:<9} {:<18} N={:<2} {:<11} auc_bias={:>8.4} auc_rmse={:>8.4} cmax_bias={:>8.4} cmax_rmse={:>8.4} lambda_z_valid={}/{}",
            cell.route,
            cell.weight_preset,
            cell.n_samples,
            cell.design_kind,
            cell.auc_bias,
            cell.auc_rmse,
            cell.cmax_bias,
            cell.cmax_rmse,
            cell.lambda_z_n_valid,
            cell.replicates,
        );
    }

    Ok(())
}

fn design_pair<'a>(
    cells: &'a [SamplingDesignCalibrationCell],
    route: &str,
    preset: &str,
    n: usize,
) -> (
    Option<&'a SamplingDesignCalibrationCell>,
    Option<&'a SamplingDesignCalibrationCell>,
) {
    let optimized = cells.iter().find(|c| {
        c.route == route
            && c.weight_preset == preset
            && c.n_samples == n
            && c.design_kind == "optimized"
    });
    let naive = cells.iter().find(|c| {
        c.route == route
            && c.weight_preset == preset
            && c.n_samples == n
            && c.design_kind == "naive_even"
    });
    (optimized, naive)
}

fn render_readme(report: &SamplingDesignCalibrationReport) -> String {
    let mut out = String::new();
    out.push_str("# Sampling-Design Self-Simulation NCA-Recovery Calibration\n\n");
    out.push_str(
        "Self-simulation calibration/coverage research (statistical-property study on a \
        known ground truth), in the style of Phase 8/9's censoring/imputation \
        assessments and issue #31's morphometry calibration -- **not** an \
        implementation-equivalence validation against a standard tool. See \
        [`../../comparators/sampling_design/`](../../comparators/sampling_design/) for \
        that distinct check (an independent `scipy.optimize` cross-check of \
        opnca's optimizer convergence quality on the same explicit objective).\n\n",
    );
    out.push_str(
        "**Question asked**: for a fixed sample-count constraint N, does the \
        gradient-optimized sampling design (`opnca_ml::propose_sampling_design`) \
        recover known AUClast/Cmax/lambda_z better than a naive evenly-spaced design \
        at the same N, when real production `TensorEngine` kernels are run on \
        realistically noisy simulated profiles? Population inter-individual \
        variability is deliberately disabled in this study (every replicate shares \
        the same true PK parameters, varying only by measurement noise) so the \
        ground truth is exactly known in closed form -- see the module's own doc \
        comment for why.\n\n",
    );
    out.push_str(&format!(
        "**Configuration**: {} replicate profiles per cell, seed {}, N in {:?}, \
        proportional/additive measurement noise SD {}/{}.\n\n",
        report.config.replicates,
        report.config.seed,
        report.config.n_samples_values,
        report.config.sigma_prop,
        report.config.sigma_add
    ));

    out.push_str("## Results\n\n");
    out.push_str(
        "Bias/RMSE of trapezoidal AUClast and observed Cmax against the closed-form \
        truth, and terminal-slope (lambda_z) recovery among replicates where the \
        reference terminal-selection rule actually selected a terminal phase \
        (`lambda_z_valid`, which can be well below the replicate count at small N -- \
        an honest, expected finding for a short sampling schedule, not a bug).\n\n",
    );

    for route in ["iv_bolus", "oral"] {
        out.push_str(&format!("### Route: {route}\n\n"));
        for preset in ["auc_only", "auc_cmax", "auc_cmax_terminal"] {
            out.push_str(&format!("**Weight preset: `{preset}`**\n\n"));
            out.push_str("| N | Design | AUC bias | AUC RMSE | Cmax bias | Cmax RMSE | lambda_z valid | lambda_z bias | lambda_z RMSE |\n");
            out.push_str("|---:|---|---:|---:|---:|---:|---:|---:|---:|\n");
            for &n in &report.config.n_samples_values {
                let (optimized, naive) = design_pair(&report.cells, route, preset, n);
                for cell in [optimized, naive].into_iter().flatten() {
                    let (lz_bias, lz_rmse) = match (cell.lambda_z_bias, cell.lambda_z_rmse) {
                        (Some(b), Some(r)) => (format!("{b:.5}"), format!("{r:.5}")),
                        _ => ("n/a".to_string(), "n/a".to_string()),
                    };
                    out.push_str(&format!(
                        "| {} | {} | {:.4} | {:.4} | {:.4} | {:.4} | {}/{} | {} | {} |\n",
                        cell.n_samples,
                        cell.design_kind,
                        cell.auc_bias,
                        cell.auc_rmse,
                        cell.cmax_bias,
                        cell.cmax_rmse,
                        cell.lambda_z_n_valid,
                        cell.replicates,
                        lz_bias,
                        lz_rmse
                    ));
                }
            }
            out.push('\n');
        }
    }

    out.push_str(
        "## Scope and honesty notes\n\n\
        - This measures recovery of a *known* underlying curve under realistic \
        per-point measurement noise; it does not measure robustness to population \
        parameter uncertainty (IIV/IOV), which is deliberately disabled here (see the \
        module doc comment).\n\
        - The Cmax-proximity and terminal-spread objective terms are documented smooth \
        proxies (Gaussian-kernel soft-selection, sigmoid-gated weighted variance), not \
        the only possible design-optimality formulation -- see \
        `docs/guide/17_optimal_sampling_design.md`.\n\
        - Whether `weight_cmax`/`weight_terminal` measurably improve recovery over the \
        AUC-only default depends on the route, N, and how much the AUC objective \
        alone already happens to spread samples usefully; the table above reports \
        this as measured, not assumed.\n\n\
        ## Regenerating\n\n\
        ```bash\n\
        cargo run -p opnca-ml --example run_sampling_design_calibration\n\
        ```\n",
    );

    out
}
