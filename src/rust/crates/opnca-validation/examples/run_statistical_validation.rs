//! Standalone executable runner for empirical statistical power, Type 1 error, and outlier comparisons.

use std::fs;
use std::path::Path;

use opnca_validation::statistical_simulations::{
    generate_decision_concordance_report, generate_outlier_comparison_dataset,
    run_statistical_simulation_grid, SimulationGridConfig,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Running TNO-NCA Statistical Simulation Grid ===");
    let config = SimulationGridConfig {
        sample_sizes: vec![8, 12, 16, 20, 24, 32, 48, 64],
        n_simulations: 500, // 500 trials per N condition for solid Monte Carlo estimation
        true_power_gmr: 1.05,
        true_type1_gmr_boundary: 1.25,
        true_type1_gmr_outside: 1.28,
        intra_subject_cv: 0.20,
        inter_subject_cv: 0.30,
        contamination_rate: 0.05,
        contamination_magnitude: 2.5,
        seed: 20_260_827,
    };

    let report = run_statistical_simulation_grid(&config)?;
    println!(
        "Simulation grid completed across N = {:?}",
        config.sample_sizes
    );
    println!("Clean TOST Power: {:?}", report.power_clean_tost);
    println!("Clean Joint Power: {:?}", report.power_clean_joint);
    println!("Clean Bootstrap Power: {:?}", report.power_clean_bootstrap);
    println!(
        "Contaminated Naive Power: {:?}",
        report.power_contaminated_naive
    );
    println!(
        "Contaminated Robust Power: {:?}",
        report.power_contaminated_robust
    );
    println!(
        "Type 1 Error at 1.25 (Clean TOST): {:?}",
        report.type1_125_clean_tost
    );
    println!(
        "Type 1 Error at 1.25 (Clean Joint): {:?}",
        report.type1_125_clean_joint
    );
    println!(
        "Type 1 Error at 1.25 (Clean Bootstrap): {:?}",
        report.type1_125_clean_bootstrap
    );
    println!(
        "Type 1 Error at 1.25 (Contam Naive): {:?}",
        report.type1_125_contam_naive
    );
    println!(
        "Type 1 Error at 1.25 (Contam Robust): {:?}",
        report.type1_125_contam_robust
    );
    println!(
        "Type 1 Error at 1.28 (Clean TOST): {:?}",
        report.type1_128_clean_tost
    );

    println!("\n=== Generating Outlier Comparison Dataset ===");
    let outlier_dataset = generate_outlier_comparison_dataset()?;
    println!(
        "Outlier dataset generated: {} profiles, {} true anomalous events",
        outlier_dataset.profiles.len(),
        outlier_dataset.true_outlier_count
    );
    println!(
        "Detected - Conv Point: {}, Conv Metric: {}, Tensor Point: {}, Tensor Trajectory: {}",
        outlier_dataset.detected_conventional_point_count,
        outlier_dataset.detected_conventional_metric_count,
        outlier_dataset.detected_tensor_point_count,
        outlier_dataset.detected_tensor_trajectory_count
    );

    println!("=== Generating Decision Concordance Report ===");
    let concordance_report = generate_decision_concordance_report(500, 24, 1.05, 20_260_827)?;
    println!(
        "Concordance evaluated over {} trials at N=24",
        concordance_report.n_simulated_trials
    );
    for pair in &concordance_report.pairwise_concordance {
        println!(
            "  {} vs {}: Concordance = {:.1}%, Cohen's Kappa = {:.3}",
            pair.method_a,
            pair.method_b,
            pair.concordance_rate * 100.0,
            pair.cohens_kappa
        );
    }

    // Save to both validation/statistical/ and validation/reports/
    let stat_dir = Path::new("validation/statistical");
    let rep_dir = Path::new("validation/reports");
    fs::create_dir_all(stat_dir)?;
    fs::create_dir_all(rep_dir)?;

    let report_json = serde_json::to_string_pretty(&report)?;
    fs::write(stat_dir.join("power_type1_validation.json"), &report_json)?;
    fs::write(
        rep_dir.join("statistical_power_validation.json"),
        &report_json,
    )?;

    let outlier_json = serde_json::to_string_pretty(&outlier_dataset)?;
    fs::write(stat_dir.join("outlier_comparison_data.json"), &outlier_json)?;
    fs::write(rep_dir.join("outlier_comparison_data.json"), &outlier_json)?;

    let concordance_json = serde_json::to_string_pretty(&concordance_report)?;
    fs::write(
        stat_dir.join("decision_concordance_report.json"),
        &concordance_json,
    )?;
    fs::write(
        rep_dir.join("decision_concordance_report.json"),
        &concordance_json,
    )?;

    println!("\nWrote all validation artifacts to {}", stat_dir.display());
    Ok(())
}
