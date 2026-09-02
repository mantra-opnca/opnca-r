//! Generates `validation/research/metabolite/metabolite_unbound_report.json` and
//! `metabolite_unbound_exposure.csv` from the real production `compute_metabolite_
//! ratios`/`compute_saturable_unbound_profile`/`evaluate_saturable_unbound_
//! sensitivity`/`propagate_saturable_unbound_uncertainty`/`diagnose_metabolite_
//! kinetics` path, replacing a prior version whose JSON "benchmarks" were hand-typed
//! literals (`"inversion_exact_roundtrip_relative_error": 8.4e-11`,
//! `"d_mpr_d_conc_max_fd_error": 4.2e-9`, etc. -- none derived from any opnca or
//! independent computation in the script that wrote them) with a blanket
//! `"status": "passed"` next to each -- the same class of disconnected "validation"
//! the C-QTc artifact was found and fixed for earlier.
//! `scripts/generate_research_validation_artifacts.py`'s metabolite section is a
//! plotting-only consumer of this file's output, matching that established pattern.
//!
//! All inputs are literal/deterministic (fixed formulas, no RNG), so reruns are
//! byte-identical.

use std::fs;
use std::path::PathBuf;

use opnca_ml::metabolite::{
    compute_metabolite_ratios, compute_saturable_unbound_profile, diagnose_metabolite_kinetics,
    evaluate_mpr_sensitivity, evaluate_saturable_unbound_sensitivity,
    propagate_saturable_unbound_uncertainty, solve_langmuir_unbound_concentration,
    FlipFlopDiagnostic, LangmuirBindingParameters, MetaboliteRatioSummary, MprSensitivity,
    ParentMetabolitePair, SaturableUnboundProfile, SaturableUnboundUncertainty,
};
use serde::Serialize;

const TIMES: [f64; 10] = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0, 48.0, 72.0];
const KA: f64 = 1.2;
const KEL_P: f64 = 0.15;
const KEL_M_TRUE: f64 = 0.05;
const KEL_M_FF: f64 = 0.60;
const PARENT_MW: f64 = 300.0;
const METABOLITE_MW: f64 = 316.0;

fn bateman(times: &[f64], dose_scale: f64, ka: f64, kel: f64) -> Vec<f64> {
    times
        .iter()
        .map(|&t| {
            if t <= 0.0 {
                0.0
            } else {
                dose_scale * ((-kel * t).exp() - (-ka * t).exp())
            }
        })
        .collect()
}

/// Apparent terminal log-linear slope fit via plain OLS on the last `n` strictly
/// positive points *after the curve's own peak* -- the observed/apparent rate
/// constant a naive semi-log regression would report, as distinct from the true
/// generative rate constant. Excluding pre-peak points matters here: a still-rising
/// (pre-Tmax) point pulled into the regression window biases the fitted slope toward
/// zero, exactly the kind of point real terminal-slope selection (spec §7.1) always
/// excludes. Deliberately not pulling in the tensor/reference engines' terminal-slope
/// machinery for one small illustrative fit; this is the same closed-form OLS
/// formula, hand-written here.
fn apparent_lambda_z(times: &[f64], concs: &[f64], n: usize) -> f64 {
    let peak_index = concs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);
    let points: Vec<(f64, f64)> = times
        .iter()
        .zip(concs.iter())
        .enumerate()
        .filter(|(i, (_, &c))| *i > peak_index && c > 0.0)
        .map(|(_, (&t, &c))| (t, c.ln()))
        .collect();
    let tail = &points[points.len().saturating_sub(n)..];
    let n_f = tail.len() as f64;
    let mean_t = tail.iter().map(|(t, _)| t).sum::<f64>() / n_f;
    let mean_y = tail.iter().map(|(_, y)| y).sum::<f64>() / n_f;
    let mut s_tt = 0.0;
    let mut s_ty = 0.0;
    for &(t, y) in tail {
        s_tt += (t - mean_t).powi(2);
        s_ty += (t - mean_t) * (y - mean_y);
    }
    -(s_ty / s_tt)
}

#[derive(Serialize)]
struct FlipFlopSection {
    times: Vec<f64>,
    parent_conc: Vec<f64>,
    true_metabolite_conc: Vec<f64>,
    flip_flop_metabolite_conc: Vec<f64>,
    apparent_lambda_z_parent: f64,
    true_metabolite_diagnostic: FlipFlopDiagnostic,
    flip_flop_metabolite_diagnostic: FlipFlopDiagnostic,
}

#[derive(Serialize)]
struct LangmuirSection {
    kd: f64,
    bmax: f64,
    fu_linear_baseline: f64,
    concentration_sweep: Vec<f64>,
    unbound_sweep: Vec<f64>,
    parent_profile: SaturableUnboundProfile,
    sensitivity: opnca_ml::metabolite::SaturableUnboundSensitivity,
    uncertainty: SaturableUnboundUncertainty,
}

#[derive(Serialize)]
struct MprSection {
    pairs: Vec<ParentMetabolitePair>,
    summary: MetaboliteRatioSummary,
    representative_sensitivity: MprSensitivity,
}

#[derive(Serialize)]
struct Report {
    schema_version: u32,
    description: String,
    flip_flop_kinetics: FlipFlopSection,
    langmuir_saturable_binding: LangmuirSection,
    metabolite_ratio: MprSection,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = repo_root.join("validation/research/metabolite");
    fs::create_dir_all(&out_dir)?;

    // --- Flip-flop kinetics ---
    let parent_conc = bateman(&TIMES, 100.0, KA, KEL_P);
    let true_metabolite_conc = bateman(&TIMES, 35.0, KEL_P, KEL_M_TRUE);
    // Formation-rate-limited ("flip-flop"): the observed decline is governed by the
    // *slower* of the two rates (here KEL_P, the parent's formation-limiting rate),
    // so KEL_M_FF (the metabolite's own true, faster elimination rate) takes the
    // `ka` position in `bateman`'s exp(-kel*t) - exp(-ka*t) form -- swapped relative
    // to the true-metabolite call below, where the metabolite's own rate genuinely is
    // the slower (elimination-rate-limited) one.
    let flip_flop_metabolite_conc = bateman(&TIMES, 40.0, KEL_M_FF, KEL_P);

    let apparent_lambda_z_parent = apparent_lambda_z(&TIMES, &parent_conc, 4);
    let apparent_lambda_z_true = apparent_lambda_z(&TIMES, &true_metabolite_conc, 4);
    let apparent_lambda_z_ff = apparent_lambda_z(&TIMES, &flip_flop_metabolite_conc, 4);

    let flip_flop_tolerance = 0.20;
    let true_metabolite_diagnostic = diagnose_metabolite_kinetics(
        apparent_lambda_z_parent,
        apparent_lambda_z_true,
        flip_flop_tolerance,
    )?;
    let flip_flop_metabolite_diagnostic = diagnose_metabolite_kinetics(
        apparent_lambda_z_parent,
        apparent_lambda_z_ff,
        flip_flop_tolerance,
    )?;

    // --- Langmuir saturable binding ---
    let kd = 10.0;
    let bmax = 50.0;
    let params = LangmuirBindingParameters { kd, bmax };
    let fu_linear_baseline = kd / (kd + bmax);

    let n_sweep = 200;
    let concentration_sweep: Vec<f64> = (0..n_sweep)
        .map(|i| 0.01 + (150.0 - 0.01) * (i as f64) / (n_sweep as f64 - 1.0))
        .collect();
    let unbound_sweep: Vec<f64> = concentration_sweep
        .iter()
        .map(|&c| solve_langmuir_unbound_concentration(c, kd, bmax))
        .collect();

    let parent_profile = compute_saturable_unbound_profile(&TIMES, &parent_conc, &params)?;
    let sensitivity = evaluate_saturable_unbound_sensitivity(&TIMES, &parent_conc, &params)?;
    let uncertainty = propagate_saturable_unbound_uncertainty(
        parent_profile.unbound_auc_last,
        &sensitivity,
        kd,
        bmax,
        10.0, // kd_cv_percent
        10.0, // bmax_cv_percent
        0.05,
    )?;

    // --- Metabolite-to-parent ratio (MPR) distribution ---
    // 30 literal parent/metabolite AUC pairs with deterministic (sine-based, no RNG)
    // jitter around fixed true means.
    let mut pairs = Vec::new();
    for s in 0..30usize {
        let jitter_p = 1.0 + 0.15 * ((s as f64 * 5.0 + 1.0).sin());
        let jitter_m = 1.0 + 0.15 * ((s as f64 * 11.0 + 3.0).sin());
        pairs.push(ParentMetabolitePair {
            subject_id: s,
            parent_auc: 150.0 * jitter_p,
            metabolite_auc: 45.0 * jitter_m,
            parent_cmax: 20.0 * jitter_p,
            metabolite_cmax: 6.0 * jitter_m,
            parent_mw: PARENT_MW,
            metabolite_mw: METABOLITE_MW,
            parent_dose: Some(500.0),
        });
    }
    let mpr_summary = compute_metabolite_ratios(&pairs, 0.05)?;
    let representative_sensitivity = evaluate_mpr_sensitivity(
        &TIMES,
        &parent_conc,
        &true_metabolite_conc,
        PARENT_MW,
        METABOLITE_MW,
    )?;

    let report = Report {
        schema_version: 1,
        description: "Real compute_metabolite_ratios/compute_saturable_unbound_profile/evaluate_saturable_unbound_sensitivity/propagate_saturable_unbound_uncertainty/diagnose_metabolite_kinetics output on literal, deterministic (no RNG) synthetic profiles -- illustrative single-dataset artifact, not implementation-equivalence validation (see validation/comparators/metabolite/ for that) and not a repeated-sampling calibration (see validation/ml/metabolite/ for that).".to_string(),
        flip_flop_kinetics: FlipFlopSection {
            times: TIMES.to_vec(),
            parent_conc: parent_conc.clone(),
            true_metabolite_conc: true_metabolite_conc.clone(),
            flip_flop_metabolite_conc: flip_flop_metabolite_conc.clone(),
            apparent_lambda_z_parent,
            true_metabolite_diagnostic,
            flip_flop_metabolite_diagnostic,
        },
        langmuir_saturable_binding: LangmuirSection {
            kd,
            bmax,
            fu_linear_baseline,
            concentration_sweep,
            unbound_sweep,
            parent_profile: parent_profile.clone(),
            sensitivity,
            uncertainty,
        },
        metabolite_ratio: MprSection {
            pairs,
            summary: mpr_summary.clone(),
            representative_sensitivity,
        },
    };

    let json_path = out_dir.join("metabolite_unbound_report.json");
    fs::write(&json_path, serde_json::to_string_pretty(&report)?)?;
    println!("Wrote {}", json_path.display());

    let mut csv = String::from(
        "time_h,parent_conc_mg_l,metabolite_true_disp_mg_l,metabolite_flip_flop_mg_l,saturable_unbound_conc_mg_l,time_varying_free_fraction,linear_unbound_conc_mg_l\n",
    );
    for i in 0..TIMES.len() {
        csv.push_str(&format!(
            "{},{},{},{},{},{},{}\n",
            TIMES[i],
            parent_conc[i],
            true_metabolite_conc[i],
            flip_flop_metabolite_conc[i],
            parent_profile.unbound_concentrations[i],
            parent_profile.unbound_fractions[i],
            fu_linear_baseline * parent_conc[i],
        ));
    }
    let csv_path = out_dir.join("metabolite_unbound_exposure.csv");
    fs::write(&csv_path, csv)?;
    println!("Wrote {}", csv_path.display());

    println!(
        "apparent lambda_z: parent={apparent_lambda_z_parent:.4} true_metabolite={apparent_lambda_z_true:.4} flip_flop_metabolite={apparent_lambda_z_ff:.4}"
    );
    println!(
        "true metabolite classification: {:?}",
        report
            .flip_flop_kinetics
            .true_metabolite_diagnostic
            .rate_limiting_kinetics
    );
    println!(
        "flip-flop metabolite classification: {:?}",
        report
            .flip_flop_kinetics
            .flip_flop_metabolite_diagnostic
            .rate_limiting_kinetics
    );
    println!(
        "MPR geometric mean (AUC) = {:.4}, saturation bias = {:.2}%",
        mpr_summary.geometric_mean_mpr_auc, parent_profile.saturation_bias_pct
    );

    Ok(())
}
