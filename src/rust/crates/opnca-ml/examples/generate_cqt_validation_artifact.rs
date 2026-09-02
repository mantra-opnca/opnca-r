//! Regenerates `validation/research/cqt/cqt_validation_report.json` and
//! `validation/research/cqt/cqt_simulation_results.csv` from the **real** Rust
//! `fit_cqt_model`/`evaluate_cqt_at_cmax` path.
//!
//! This replaces a previous version of these two files that were produced by
//! `scripts/generate_research_validation_artifacts.py`'s own independent
//! `np.linalg.lstsq` OLS fit — a disconnected Python re-implementation that never
//! called the real Rust estimator at all, and whose numbers had drifted out of sync
//! with the hand-narrated `README.md` table describing them (confirmed by direct read
//! during this validation work: the JSON showed 16.03% slope-recovery error and a
//! failed supratherapeutic ICH E14 result, while the README claimed 0.19% error and a
//! passing result for both exposures). This binary is now the single source of truth
//! for these two files; `scripts/generate_research_validation_artifacts.py` was edited
//! to become a plotting-only consumer of the JSON/CSV this binary writes.
//!
//! The simulation design (subject count, nominal concentrations/timepoints, true
//! parameters, diurnal placebo drift) is ported faithfully from the original Python
//! script's `generate_cqt_artifacts()`, including its exact (time, concentration)
//! pairing (`zip(nominal_times[1:], nominal_concs[1:])` pairs the first 5 of 6
//! post-baseline nominal times with the 5 post-baseline concentrations, leaving the
//! 24h timepoint unused — preserved here for design fidelity, not a bug being
//! introduced). The PRNG is `opnca_ml`'s own deterministic `Lcg` (Box-Muller normal
//! sampling), not `numpy`'s generator, so individual random draws will not match the
//! old Python output bit-for-bit — the point is matching the *statistical design*, not
//! the RNG implementation.

use std::fs;
use std::path::PathBuf;

use opnca_ml::cqt::{evaluate_cqt_at_cmax, fit_cqt_model, CqtModelConfig, CqtObservation};
use serde::Serialize;

// Mirrors `opnca_ml::sim_rng::Lcg`, which is crate-private (`pub(crate)`) and therefore
// not reachable from an example binary. Deterministic linear-congruential PRNG with
// Box-Muller normal sampling, same algorithm, independent copy for this example only.
struct Lcg {
    state: u64,
    spare_normal: Option<f64>,
}

impl Lcg {
    fn new(seed: u64) -> Self {
        Self {
            state: seed,
            spare_normal: None,
        }
    }

    fn uniform_open(&mut self) -> f64 {
        self.state = self
            .state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let mantissa = self.state >> 11;
        ((mantissa as f64) + 0.5) / ((1_u64 << 53) as f64)
    }

    fn normal(&mut self) -> f64 {
        if let Some(spare) = self.spare_normal.take() {
            return spare;
        }
        let radius = (-2.0 * self.uniform_open().ln()).sqrt();
        let angle = std::f64::consts::TAU * self.uniform_open();
        self.spare_normal = Some(radius * angle.sin());
        radius * angle.cos()
    }

    fn normal_scaled(&mut self, mean: f64, sd: f64) -> f64 {
        mean + sd * self.normal()
    }

    fn uniform_range(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.uniform_open()
    }
}

const SEED: u64 = 20_260_829;
const N_SUBJECTS: usize = 24;
const NOMINAL_CONCS: [f64; 6] = [0.0, 10.0, 25.0, 50.0, 80.0, 120.0];
const CMAX_CLINICAL: f64 = 80.0;
const CMAX_SUPRA: f64 = 140.0;
const TRUE_INTERCEPT: f64 = 1.20;
const TRUE_SLOPE: f64 = 0.052;
const SIGMA_BETWEEN_TRUE: f64 = 2.4;
const SIGMA_RESIDUAL_TRUE: f64 = 1.5;
// nominal_times[1:] paired with nominal_concs[1:] via zip (5 pairs; the original
// Python design has 6 post-baseline nominal_times entries but only 5 post-baseline
// concentrations, so the last nominal time, 24.0h, is never actually paired/used).
const NOMINAL_TIMES_POST_BASELINE: [f64; 5] = [1.0, 2.0, 4.0, 8.0, 12.0];

fn diurnal_curve(t: f64) -> f64 {
    // Matches the Python dict {0.0:0.0, 1.0:1.2, 2.0:2.8, 4.0:4.5, 8.0:3.2, 12.0:-1.5, 24.0:0.2}.
    if (t - 0.0).abs() < 1e-9 {
        0.0
    } else if (t - 1.0).abs() < 1e-9 {
        1.2
    } else if (t - 2.0).abs() < 1e-9 {
        2.8
    } else if (t - 4.0).abs() < 1e-9 {
        4.5
    } else if (t - 8.0).abs() < 1e-9 {
        3.2
    } else if (t - 12.0).abs() < 1e-9 {
        -1.5
    } else if (t - 24.0).abs() < 1e-9 {
        0.2
    } else {
        0.0
    }
}

#[derive(Debug, Clone, Serialize)]
struct SimulationRow {
    subject_id: String,
    time_h: f64,
    concentration: f64,
    rr_interval_ms: f64,
    raw_qt_ms: f64,
    qtc_fridericia_ms: f64,
    active_delta_qtc_ms: f64,
    placebo_delta_qtc_ms: f64,
    delta_delta_qtc_ms: f64,
}

fn simulate() -> Vec<SimulationRow> {
    let mut rng = Lcg::new(SEED);
    let mut subject_effects = Vec::with_capacity(N_SUBJECTS);
    for _ in 0..N_SUBJECTS {
        subject_effects.push(SIGMA_BETWEEN_TRUE * rng.normal());
    }

    let mut rows = Vec::new();
    for (s, &b_i) in subject_effects.iter().enumerate() {
        let subj_id = format!("SUBJ-{:02}", s + 1);
        let base_rr = rng.uniform_range(750.0, 1050.0);

        for (idx, &t) in NOMINAL_TIMES_POST_BASELINE.iter().enumerate() {
            let c = NOMINAL_CONCS[idx + 1];
            let actual_c = (c + rng.normal_scaled(0.0, 0.05 * c)).max(0.0);
            let rr = base_rr + rng.normal_scaled(0.0, 25.0);
            let rr_sec = rr / 1000.0;

            let pbo_diurnal = diurnal_curve(t) + rng.normal_scaled(0.0, 0.8);
            let pbo_delta_qtc =
                pbo_diurnal + 0.5 * b_i + rng.normal_scaled(0.0, SIGMA_RESIDUAL_TRUE);

            let drug_effect = TRUE_SLOPE * actual_c;
            let active_delta_qtc = TRUE_INTERCEPT
                + drug_effect
                + pbo_diurnal
                + b_i
                + rng.normal_scaled(0.0, SIGMA_RESIDUAL_TRUE);

            let raw_qt = 400.0 * rr_sec.powf(1.0 / 3.0) + active_delta_qtc;
            let qtc = raw_qt / rr_sec.powf(1.0 / 3.0);
            let delta_delta_qtc = active_delta_qtc - pbo_delta_qtc;

            rows.push(SimulationRow {
                subject_id: subj_id.clone(),
                time_h: t,
                concentration: actual_c,
                rr_interval_ms: rr,
                raw_qt_ms: raw_qt,
                qtc_fridericia_ms: qtc,
                active_delta_qtc_ms: active_delta_qtc,
                placebo_delta_qtc_ms: pbo_delta_qtc,
                delta_delta_qtc_ms: delta_delta_qtc,
            });
        }
    }
    rows
}

fn write_csv(rows: &[SimulationRow], path: &PathBuf) -> std::io::Result<()> {
    let mut out = String::new();
    out.push_str(
        "subject_id,time_h,concentration,rr_interval_ms,raw_qt_ms,qtc_fridericia_ms,active_delta_qtc_ms,placebo_delta_qtc_ms,delta_delta_qtc_ms\n",
    );
    for r in rows {
        out.push_str(&format!(
            "{},{},{},{},{},{},{},{},{}\n",
            r.subject_id,
            r.time_h,
            r.concentration,
            r.rr_interval_ms,
            r.raw_qt_ms,
            r.qtc_fridericia_ms,
            r.active_delta_qtc_ms,
            r.placebo_delta_qtc_ms,
            r.delta_delta_qtc_ms
        ));
    }
    fs::write(path, out)
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("# C-QTc Rust-native validation artifact generator\n");

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/research/cqt");
    fs::create_dir_all(&out_dir)?;

    let rows = simulate();

    let csv_path = out_dir.join("cqt_simulation_results.csv");
    write_csv(&rows, &csv_path)?;
    println!("Wrote {}", csv_path.display());

    let observations: Vec<CqtObservation> = rows
        .iter()
        .map(|r| {
            // subject index recovered from "SUBJ-NN" (1-based) back to a 0-based id.
            let subject_id: usize = r.subject_id[5..].parse::<usize>().unwrap() - 1;
            CqtObservation {
                subject_id,
                concentration: r.concentration,
                delta_qtc: r.delta_delta_qtc_ms,
                time: Some(r.time_h),
            }
        })
        .collect();

    let config = CqtModelConfig::default();
    let fit = fit_cqt_model(&observations, &config)?;
    let (therapeutic, supratherapeutic) =
        evaluate_cqt_at_cmax(&fit, CMAX_CLINICAL, Some(CMAX_SUPRA), &config);
    let supratherapeutic = supratherapeutic.expect("supratherapeutic cmax was provided");

    let intercept_abs_error = (fit.intercept - TRUE_INTERCEPT).abs();
    let slope_relative_error = (fit.slope - TRUE_SLOPE).abs() / TRUE_SLOPE;
    let sigma_between_relative_error =
        (fit.sigma_between - SIGMA_BETWEEN_TRUE).abs() / SIGMA_BETWEEN_TRUE;

    let report = CqtValidationReport {
        module: "cqt",
        scope: "experimental_research",
        issue: 34,
        generator: "opnca-ml example generate_cqt_validation_artifact (Rust-native; \
                    calls the real fit_cqt_model/evaluate_cqt_at_cmax production path, \
                    not an independent Python re-implementation)",
        seed: SEED,
        simulation: SimulationDesign {
            n_subjects: N_SUBJECTS,
            nominal_concentrations: NOMINAL_CONCS.to_vec(),
            cmax_clinical: CMAX_CLINICAL,
            cmax_supra: CMAX_SUPRA,
            true_intercept: TRUE_INTERCEPT,
            true_slope: TRUE_SLOPE,
            sigma_between_true: SIGMA_BETWEEN_TRUE,
            sigma_residual_true: SIGMA_RESIDUAL_TRUE,
        },
        fit: FitSummary {
            intercept: fit.intercept,
            slope: fit.slope,
            se_intercept: fit.se_intercept,
            se_slope: fit.se_slope,
            cov_intercept_slope: fit.cov_intercept_slope,
            sigma_between: fit.sigma_between,
            sigma_residual: fit.sigma_residual,
            p_value_slope: fit.p_value_slope,
            r_squared: fit.r_squared,
            n_observations: fit.n_observations,
            n_subjects: fit.n_subjects,
            residual_df: fit.residual_df,
        },
        recovery_error: RecoveryError {
            intercept_abs_error_ms: intercept_abs_error,
            slope_relative_error,
            sigma_between_relative_error,
        },
        ich_e14_evaluation: IchE14Evaluation {
            therapeutic: CmaxEvaluation {
                cmax: CMAX_CLINICAL,
                predicted_delta_delta_qtc_ms: therapeutic.predicted_delta_qtc,
                se_ms: therapeutic.se_prediction,
                ci_lower_ms: therapeutic.ci_lower,
                ci_upper_ms: therapeutic.ci_upper,
                ich_e14_negative: therapeutic.ich_e14_negative,
            },
            supratherapeutic: CmaxEvaluation {
                cmax: CMAX_SUPRA,
                predicted_delta_delta_qtc_ms: supratherapeutic.predicted_delta_qtc,
                se_ms: supratherapeutic.se_prediction,
                ci_lower_ms: supratherapeutic.ci_lower,
                ci_upper_ms: supratherapeutic.ci_upper,
                ich_e14_negative: supratherapeutic.ich_e14_negative,
            },
        },
    };

    let json_path = out_dir.join("cqt_validation_report.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    println!(
        "\nintercept={:.4} (true {:.2}), slope={:.5} (true {:.3}, rel.err={:.2}%), \
         sigma_between={:.3} (true {:.2})",
        fit.intercept,
        TRUE_INTERCEPT,
        fit.slope,
        TRUE_SLOPE,
        slope_relative_error * 100.0,
        fit.sigma_between,
        SIGMA_BETWEEN_TRUE
    );
    println!(
        "therapeutic Cmax={}: predicted={:.2}ms, upper90CI={:.2}ms, ich_e14_negative={}",
        CMAX_CLINICAL,
        therapeutic.predicted_delta_qtc,
        therapeutic.ci_upper,
        therapeutic.ich_e14_negative
    );
    println!(
        "supratherapeutic Cmax={}: predicted={:.2}ms, upper90CI={:.2}ms, ich_e14_negative={}",
        CMAX_SUPRA,
        supratherapeutic.predicted_delta_qtc,
        supratherapeutic.ci_upper,
        supratherapeutic.ich_e14_negative
    );

    Ok(())
}

#[derive(Debug, Clone, Serialize)]
struct SimulationDesign {
    n_subjects: usize,
    nominal_concentrations: Vec<f64>,
    cmax_clinical: f64,
    cmax_supra: f64,
    true_intercept: f64,
    true_slope: f64,
    sigma_between_true: f64,
    sigma_residual_true: f64,
}

#[derive(Debug, Clone, Serialize)]
struct FitSummary {
    intercept: f64,
    slope: f64,
    se_intercept: f64,
    se_slope: f64,
    cov_intercept_slope: f64,
    sigma_between: f64,
    sigma_residual: f64,
    p_value_slope: f64,
    r_squared: f64,
    n_observations: usize,
    n_subjects: usize,
    residual_df: usize,
}

#[derive(Debug, Clone, Serialize)]
struct RecoveryError {
    intercept_abs_error_ms: f64,
    slope_relative_error: f64,
    sigma_between_relative_error: f64,
}

#[derive(Debug, Clone, Serialize)]
struct CmaxEvaluation {
    cmax: f64,
    predicted_delta_delta_qtc_ms: f64,
    se_ms: f64,
    ci_lower_ms: f64,
    ci_upper_ms: f64,
    ich_e14_negative: bool,
}

#[derive(Debug, Clone, Serialize)]
struct IchE14Evaluation {
    therapeutic: CmaxEvaluation,
    supratherapeutic: CmaxEvaluation,
}

#[derive(Debug, Clone, Serialize)]
struct CqtValidationReport {
    module: &'static str,
    scope: &'static str,
    issue: u32,
    generator: &'static str,
    seed: u64,
    simulation: SimulationDesign,
    fit: FitSummary,
    recovery_error: RecoveryError,
    ich_e14_evaluation: IchE14Evaluation,
}
