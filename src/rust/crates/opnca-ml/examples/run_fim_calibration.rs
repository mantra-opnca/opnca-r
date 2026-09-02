//! Runs synthetic-ground-truth Monte Carlo calibration and Neural-ODE corpus validation
//! for FIM analysis, base model identification, and robust initial estimate (IE) provision.
//!
//! Outputs:
//! - `validation/ml/fim_analysis/calibration_assessment.json`
//! - Updates `validation/ml/fim_analysis/README.md`

use std::fs::{create_dir_all, write};
use std::path::PathBuf;

use opnca_ml::geometry::{run_fim_calibration, FimCalibrationConfig};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Running FIM Analysis & Base Model Calibration Assessment ===");
    let root_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = root_dir.join("validation/ml/fim_analysis");
    create_dir_all(&out_dir)?;

    let config = FimCalibrationConfig {
        n_replications: 100,
        seed: 20_260_830,
        corpus_profiles: 96,
        ..Default::default()
    };

    let report = run_fim_calibration(&config)?;

    let json_path = out_dir.join("calibration_assessment.json");
    let json_str = serde_json::to_string_pretty(&report)?;
    write(&json_path, &json_str)?;
    println!("Wrote calibration report to {}", json_path.display());

    println!("\n--- Calibration Results Summary ---");
    for s in &report.scenarios {
        println!(
            "Scenario: {:<38} | Ident Acc: {:>5.1}% | Overparam Rej: {:>5.1}% | IE Conv: {:>5.1}% | Avg Cond: {:>8.1}",
            s.scenario_name,
            s.base_model_identification_accuracy_pct,
            s.overparameterization_rejection_rate_pct,
            s.ie_convergence_rate_pct,
            s.average_condition_number,
        );
    }

    println!("\n--- Neural-ODE Synthetic Corpus Evaluation ---");
    println!(
        "Total evaluated profiles: {}",
        report.corpus_evaluation.total_profiles
    );
    println!(
        "Disposition identification accuracy: {:.1}%",
        report
            .corpus_evaluation
            .disposition_identification_accuracy_pct
    );
    println!(
        "Overparameterization rejection rate: {:.1}%",
        report
            .corpus_evaluation
            .overparameterization_rejection_rate_pct
    );
    println!(
        "IE convergence rate: {:.1}%",
        report.corpus_evaluation.ie_convergence_rate_pct
    );
    println!(
        "Average iterations to converge: {:.1}",
        report.corpus_evaluation.average_iterations_to_converge
    );

    Ok(())
}
