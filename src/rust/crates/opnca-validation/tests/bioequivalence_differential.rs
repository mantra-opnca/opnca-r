//! Differential and analytical validation tests for bioequivalence, joint TOST, and decision sensitivities.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::ExposureSpec;
use opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference;
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::bioequivalence::{
    compute_decision_sensitivity, evaluate_bioequivalence, evaluate_joint_bioequivalence,
    wild_bootstrap_bioequivalence,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, BioequivalenceCriteria, CrossoverDesignSpec,
    CrossoverDesignType, MetricId, ProfileId, Route, UnitSpecification,
};

fn create_crossover_batch(gmr_true: f64, n_subjects: usize) -> (BatchInput, CrossoverDesignSpec) {
    // 2x2 crossover: N subjects, 2 periods (2*N profiles).
    // Seq 0 (RT): Period 0 = R (dose=100), Period 1 = T (dose=100*gmr_true)
    // Seq 1 (TR): Period 0 = T (dose=100*gmr_true), Period 1 = R (dose=100)
    let n_profiles = n_subjects * 2;
    let n_time = 6;
    let times = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0];

    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));

    let mut subject_sequence = Vec::with_capacity(n_subjects);
    let mut profile_subject = Vec::with_capacity(n_profiles);
    let mut profile_period = Vec::with_capacity(n_profiles);
    let mut profile_treatment = Vec::with_capacity(n_profiles);

    for s in 0..n_subjects {
        let seq = s % 2; // 0: RT, 1: TR
        subject_sequence.push(seq);

        for p in 0..2 {
            let prof_idx = s * 2 + p;
            profile_subject.push(s);
            profile_period.push(p);

            let is_test = (seq == 0 && p == 1) || (seq == 1 && p == 0);
            let trt = if is_test { "T" } else { "R" };
            profile_treatment.push(trt.to_string());

            let scale = if is_test { gmr_true } else { 1.0 };
            // Add slight subject inter-individual variation
            let subj_effect =
                1.0 + 0.05 * (s as f64 - (n_subjects as f64 / 2.0)) / n_subjects as f64;

            for (t_idx, &t) in times.iter().enumerate() {
                actual_time[[prof_idx, t_idx]] = t;
                let c =
                    scale * subj_effect * 10.0 * (-(0.1 * t)).exp() * (1.0 - (-(1.0 * t)).exp());
                concentration[[prof_idx, t_idx]] = c.max(0.0);
            }
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    };

    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::TwoByTwo,
        sequences: vec!["RT".into(), "TR".into()],
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    };

    (batch, design)
}

#[test]
fn two_by_two_crossover_bioequivalence_matches_reference_engine() {
    let (batch, design) = create_crossover_batch(1.05, 24);
    let criteria = BioequivalenceCriteria::default();

    let tensor_summary = evaluate_bioequivalence(
        &te(),
        &batch,
        &design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();
    let ref_summary = evaluate_bioequivalence_reference(
        &re(),
        &batch,
        &design,
        &criteria,
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert!((tensor_summary.geometric_mean_ratio - ref_summary.geometric_mean_ratio).abs() < 1e-10);
    assert!((tensor_summary.ci_lower - ref_summary.ci_lower).abs() < 1e-10);
    assert!((tensor_summary.ci_upper - ref_summary.ci_upper).abs() < 1e-10);
    assert_eq!(
        tensor_summary.is_be_regulatory,
        ref_summary.is_be_regulatory
    );
    assert!(tensor_summary.is_be_regulatory);
    assert!((tensor_summary.geometric_mean_ratio - 1.05).abs() < 0.01);
}

/// Deterministic xorshift-derived value in `[-1, 1]`, for reproducible per-profile
/// shape jitter below (same fixed-seed/documented-noise-model convention as
/// `scripts/generate_be_2x2_sample.py`).
fn deterministic_unit_noise(seed: u64, index: usize) -> f64 {
    let mut x = seed
        .wrapping_add(index as u64)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    ((x >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// Like `create_crossover_batch`, but perturbs each *profile's* absorption/elimination
/// rate constants independently (not just a shared per-subject amplitude). Plain
/// `create_crossover_batch` makes every profile an exact scalar multiple of one shared
/// time-course shape, so a subject's within-subject (T - R) contrast is mathematically
/// identical for AUC and Cmax (both linear functionals of the same shape curve) —
/// exactly zero real variance across subjects for either metric, which is the correct
/// input for the marginal TOST/bootstrap/sensitivity tests it's used for elsewhere in
/// this file, but degenerate for a joint AUC-Cmax covariance estimate (the true
/// covariance matrix is exactly singular; the older hardcoded-constant implementation
/// masked this, and an earlier version of the real implementation numerically "passed"
/// on this shared fixture only via floating-point rounding noise at the ~1e-16 scale,
/// not real signal — see `invert_2x2_covariance`'s absolute variance floor). Independent
/// per-profile rate-constant jitter breaks the exact proportionality between AUC and
/// Cmax, giving a genuinely non-degenerate (still positively correlated, as real PK
/// data usually is) joint covariance structure.
fn create_crossover_batch_with_shape_variation(
    gmr_true: f64,
    n_subjects: usize,
    seed: u64,
) -> (BatchInput, CrossoverDesignSpec) {
    let n_profiles = n_subjects * 2;
    let n_time = 6;
    let times = [0.0, 1.0, 2.0, 4.0, 8.0, 12.0];

    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));

    let mut subject_sequence = Vec::with_capacity(n_subjects);
    let mut profile_subject = Vec::with_capacity(n_profiles);
    let mut profile_period = Vec::with_capacity(n_profiles);
    let mut profile_treatment = Vec::with_capacity(n_profiles);

    for s in 0..n_subjects {
        let seq = s % 2;
        subject_sequence.push(seq);

        for p in 0..2 {
            let prof_idx = s * 2 + p;
            profile_subject.push(s);
            profile_period.push(p);

            let is_test = (seq == 0 && p == 1) || (seq == 1 && p == 0);
            let trt = if is_test { "T" } else { "R" };
            profile_treatment.push(trt.to_string());

            let scale = if is_test { gmr_true } else { 1.0 };
            let subj_effect =
                1.0 + 0.05 * (s as f64 - (n_subjects as f64 / 2.0)) / n_subjects as f64;
            // Independent per-profile (not per-subject) shape jitter on ka/ke.
            let ka = 1.0 + 0.20 * deterministic_unit_noise(seed, prof_idx * 2);
            let ke = 0.1 + 0.02 * deterministic_unit_noise(seed, prof_idx * 2 + 1);

            for (t_idx, &t) in times.iter().enumerate() {
                actual_time[[prof_idx, t_idx]] = t;
                let c = scale * subj_effect * 10.0 * (-(ke * t)).exp() * (1.0 - (-(ka * t)).exp());
                concentration[[prof_idx, t_idx]] = c.max(0.0);
            }
        }
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "ng/mL".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        },
    };

    let design = CrossoverDesignSpec {
        design_type: CrossoverDesignType::TwoByTwo,
        sequences: vec!["RT".into(), "TR".into()],
        subject_sequence,
        profile_period,
        profile_treatment,
        profile_subject,
    };

    (batch, design)
}

#[test]
fn joint_bivariate_bioequivalence_evaluates_simultaneous_acceptance() {
    let (batch, design) = create_crossover_batch_with_shape_variation(1.02, 24, 20260828);
    let criteria = BioequivalenceCriteria::default();

    let joint =
        evaluate_joint_bioequivalence(&te(), &batch, &design, &criteria, &ExposureSpec::default())
            .unwrap();
    assert!(joint.joint_passed);
    assert!(joint.auc_summary.is_be_regulatory);
    assert!(joint.cmax_summary.is_be_regulatory);
    assert!(joint.correlation_auc_cmax > 0.0 && joint.correlation_auc_cmax < 1.0);
    assert!(joint.hotelling_f_stat.is_finite() && joint.hotelling_f_stat >= 0.0);
    assert!((0.0..=1.0).contains(&joint.joint_p_value));
}

#[test]
fn joint_bivariate_bioequivalence_p_value_responds_to_a_real_treatment_difference() {
    // A genuine, real Hotelling statistic must be *sensitive* to the underlying data,
    // not a constant — this is the property the old hardcoded `joint_p_value = 0.01`
    // could never have satisfied. With no true difference (gmr_true = 1.0) the joint
    // p-value should not reject; with a large true difference and adequate n it should.
    let criteria = BioequivalenceCriteria::default();

    let (batch_null, design_null) = create_crossover_batch_with_shape_variation(1.0, 30, 20260828);
    let joint_null = evaluate_joint_bioequivalence(
        &te(),
        &batch_null,
        &design_null,
        &criteria,
        &ExposureSpec::default(),
    )
    .unwrap();

    let (batch_diff, design_diff) = create_crossover_batch_with_shape_variation(1.6, 30, 20260828);
    let joint_diff = evaluate_joint_bioequivalence(
        &te(),
        &batch_diff,
        &design_diff,
        &criteria,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert!(joint_null.joint_p_value > 0.05);
    assert!(joint_diff.joint_p_value < 0.01);
    assert!(joint_diff.hotelling_f_stat > joint_null.hotelling_f_stat);
}

#[test]
fn joint_bivariate_bioequivalence_rejects_perfectly_collinear_metrics() {
    // Regression test for the exact failure mode that let the old hardcoded
    // `correlation_auc_cmax = 0.65` go undetected: `create_crossover_batch` makes
    // every profile an exact scalar multiple of one shared shape, so AUC and Cmax
    // contrasts are perfectly collinear across subjects and no real bivariate
    // covariance can be estimated. The real implementation must say so explicitly
    // rather than return a numerically-unstable-but-technically-finite statistic.
    let (batch, design) = create_crossover_batch(1.02, 24);
    let criteria = BioequivalenceCriteria::default();

    let err =
        evaluate_joint_bioequivalence(&te(), &batch, &design, &criteria, &ExposureSpec::default())
            .unwrap_err();
    assert!(err.contains("no meaningful variation") || err.contains("collinear"));
}

#[test]
fn wild_bootstrap_recovers_consistent_confidence_interval() {
    let (batch, design) = create_crossover_batch(1.00, 20);
    let criteria = BioequivalenceCriteria::default();

    let boot = wild_bootstrap_bioequivalence(
        &te(),
        &batch,
        &design,
        &criteria,
        MetricId::AucLast,
        1000,
        20_260_827,
        &ExposureSpec::default(),
    )
    .unwrap();

    assert!(boot.bootstrap_passed);
    assert!((boot.gmr_mean - 1.0).abs() < 0.05);
    assert!(boot.bootstrap_ci_lower >= 0.80);
    assert!(boot.bootstrap_ci_upper <= 1.25);
}

#[test]
fn decision_sensitivity_matches_numerical_finite_difference() {
    let (mut batch, design) = create_crossover_batch(1.00, 12);
    let metric = MetricId::AucLast;

    let sens_report = compute_decision_sensitivity(
        &te(),
        &batch,
        &design,
        &BioequivalenceCriteria::default(),
        metric,
        &ExposureSpec::default(),
    )
    .unwrap();

    // Finite difference check on profile 0, timepoint 3
    let p = 0;
    let t = 3;
    let eps = 1e-5;
    let orig_c = batch.concentration[[p, t]];

    batch.concentration[[p, t]] = orig_c + eps;
    let gmr_plus = evaluate_bioequivalence(
        &te(),
        &batch,
        &design,
        &BioequivalenceCriteria::default(),
        metric,
        &ExposureSpec::default(),
    )
    .unwrap()
    .geometric_mean_ratio;

    batch.concentration[[p, t]] = orig_c - eps;
    let gmr_minus = evaluate_bioequivalence(
        &te(),
        &batch,
        &design,
        &BioequivalenceCriteria::default(),
        metric,
        &ExposureSpec::default(),
    )
    .unwrap()
    .geometric_mean_ratio;

    batch.concentration[[p, t]] = orig_c; // Restore

    let num_d_gmr = (gmr_plus - gmr_minus) / (2.0 * eps);
    let ana_d_gmr = sens_report.d_gmr_d_conc[[p, t]];

    assert!(
        (num_d_gmr - ana_d_gmr).abs() < 1e-4,
        "Numerical finite diff {} vs analytical derivative {}",
        num_d_gmr,
        ana_d_gmr
    );
}

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}
