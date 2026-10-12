//! Bioequivalence and outlier screening follow the production exposure path (issue #56).
//!
//! The bug these tests guard against: BE and outlier code integrated AUClast with a
//! hard-coded linear trapezoid, so under the default linear-up/log-down rule they analysed a
//! different exposure than `calculate` reports. Both engines shared the defect, so the
//! tensor-vs-reference differential tests could not see it. The checks below therefore
//! compare against the *plan execution* path `calculate` uses, not just engine against engine.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_metric_graph::execute::{execute_reference_plan, execute_tensor_plan};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, DiagnosticPolicy, ExecutionPlan, ExposureSpec,
    IntegrationMethod, IntegrationPolicy, IntervalPolicy, MissingnessPolicy, NumericalPolicy,
    OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::bioequivalence::evaluate_bioequivalence_reference;
use opnca_reference_engine::outliers::{
    compute_cohort_mean_sensitivity_reference, compute_metric_sensitivity_and_loto_reference,
    detect_trajectory_outliers_reference, screen_crossover_delta_outliers_reference,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::bioequivalence::{
    compute_decision_sensitivity, evaluate_bioequivalence, evaluate_joint_bioequivalence,
};
use opnca_tensor_engine::outliers::{
    compute_cohort_mean_sensitivity, compute_metric_sensitivity_and_loto,
    detect_trajectory_outliers, screen_crossover_delta_outliers,
};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, BioequivalenceCriteria, CrossoverDesignSpec,
    CrossoverDesignType, MetricId, OutlierScale, PointOutlierRule, ProfileId, Route,
    UnitSpecification,
};

const METHODS: [IntegrationMethod; 3] = [
    IntegrationMethod::Linear,
    IntegrationMethod::LinearUpLogDown,
    IntegrationMethod::LogDown,
];

fn te() -> TensorEngine<NdarrayBackend> {
    TensorEngine::new(NdarrayBackend)
}

fn re() -> ReferenceEngine {
    ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
}

fn spec(method: IntegrationMethod) -> ExposureSpec {
    ExposureSpec {
        integration: IntegrationPolicy {
            method,
            ..IntegrationPolicy::default()
        },
        ..ExposureSpec::default()
    }
}

/// Deterministic noise in `[-1, 1)`.
fn noise(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 33) as f64 / (1u64 << 30) as f64) - 1.0
}

/// 2x2 crossover with per-profile kinetics (distinct absorption, elimination, scale), so
/// the profiles have genuinely different shapes and plenty of declining positive segments
/// on which linear and log-down integration differ.
fn crossover(n_subjects: usize, gmr: f64) -> (BatchInput, CrossoverDesignSpec) {
    let times = [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 24.0];
    let n_time = times.len();
    let n_profiles = 2 * n_subjects;
    let mut state = 0x5eed_u64;
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut subject_sequence = Vec::new();
    let mut profile_subject = Vec::new();
    let mut profile_period = Vec::new();
    let mut profile_treatment = Vec::new();
    for s in 0..n_subjects {
        let seq = s % 2;
        subject_sequence.push(seq);
        let subject_scale = 1.0 + 0.3 * noise(&mut state);
        for period in 0..2 {
            let p = 2 * s + period;
            let is_test = (seq == 0) == (period == 1);
            profile_subject.push(s);
            profile_period.push(period);
            profile_treatment.push(if is_test { "T" } else { "R" }.to_string());
            let ka = 1.5 + 0.5 * noise(&mut state);
            let ke = 0.12 + 0.05 * noise(&mut state);
            let scale = 100.0 * subject_scale * (1.0 + 0.1 * noise(&mut state));
            for (j, &t) in times.iter().enumerate() {
                let c =
                    scale * (if is_test { gmr } else { 1.0 }) * ((-ke * t).exp() - (-ka * t).exp());
                concentration[[p, j]] = c.max(0.0);
            }
        }
    }
    let batch = BatchInput {
        concentration,
        actual_time: Array2::from_shape_fn((n_profiles, n_time), |(_, j)| times[j]),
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
                .map(|p| ProfileId(format!("P{p}")))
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

fn plan(spec: &ExposureSpec, metric: MetricId) -> ExecutionPlan {
    ExecutionPlan {
        metrics: vec![metric],
        integration: spec.integration,
        terminal: TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        },
        missingness: spec.missingness,
        blq: spec.blq,
        interval: IntervalPolicy {
            out_of_support: OutOfSupportPolicy::Reject,
        },
        route: RoutePolicy {
            require_identifiable_systemic_volume: true,
        },
        numerical: NumericalPolicy {
            time_origin_centering: true,
            deterministic_reduction: true,
        },
        diagnostics: DiagnosticPolicy {
            include_terminal_candidates: false,
            include_rejection_reasons: false,
        },
        exposure_strategy: opnca_policy::ExposureStrategy::default(),
    }
}

/// Per-profile values of `metric` exactly as `calculate` (plan execution) reports them.
fn plan_values(
    batch: &BatchInput,
    spec: &ExposureSpec,
    metric: MetricId,
    reference: bool,
) -> Vec<f64> {
    let p = plan(spec, metric);
    let results = if reference {
        execute_reference_plan(&re(), batch, &p, "ref").unwrap()
    } else {
        execute_tensor_plan(&te(), batch, &p).unwrap()
    };
    results
        .iter()
        .map(|per_profile| per_profile[0].value.unwrap_or(f64::NAN))
        .collect()
}

/// The 2x2 crossover contrast `mean(d | RT) - mean(d | TR)`, `d = 0.5 (ln Y2 - ln Y1)`.
fn crossover_contrast(design: &CrossoverDesignSpec, values: &[f64]) -> f64 {
    let (mut sum, mut n) = ([0.0f64; 2], [0.0f64; 2]);
    for s in 0..design.subject_sequence.len() {
        let at = |period: usize| {
            (0..values.len())
                .find(|&p| design.profile_subject[p] == s && design.profile_period[p] == period)
                .unwrap()
        };
        let d = 0.5 * (values[at(1)].ln() - values[at(0)].ln());
        let g = design.subject_sequence[s];
        sum[g] += d;
        n[g] += 1.0;
    }
    sum[0] / n[0] - sum[1] / n[1]
}

#[test]
fn linear_and_log_down_exposure_differ_on_this_data() {
    // Guards the premise of every other test here: the data must distinguish the rules,
    // otherwise a regression back to the linear loop would go unnoticed.
    let (batch, _) = crossover(12, 1.05);
    let lin = plan_values(
        &batch,
        &spec(IntegrationMethod::Linear),
        MetricId::AucLast,
        false,
    );
    let hyb = plan_values(
        &batch,
        &spec(IntegrationMethod::LinearUpLogDown),
        MetricId::AucLast,
        false,
    );
    assert!(lin.iter().zip(&hyb).all(|(a, b)| (a - b).abs() > 1e-6 * a));
}

#[test]
fn pure_log_down_exposure_differs_from_linear_up_log_down_on_this_data() {
    // Issue #57: `log-down` used to be an alias of `linear-up-log-down`, and every
    // per-method loop below passed vacuously for it. The crossover profiles rise to
    // Cmax, so the pure rule (log on the rise too) must differ from both other rules,
    // profile by profile, in both engines.
    let (batch, _) = crossover(12, 1.05);
    for reference in [false, true] {
        let values = |method| plan_values(&batch, &spec(method), MetricId::AucLast, reference);
        let log = values(IntegrationMethod::LogDown);
        let hyb = values(IntegrationMethod::LinearUpLogDown);
        let lin = values(IntegrationMethod::Linear);
        assert!(log.iter().zip(&hyb).all(|(a, b)| (a - b).abs() > 1e-6 * a));
        assert!(log.iter().zip(&lin).all(|(a, b)| (a - b).abs() > 1e-6 * a));
    }
}

#[test]
fn be_log_contrast_equals_contrast_of_calculate_auclast_for_each_method() {
    let (batch, design) = crossover(16, 1.05);
    let criteria = BioequivalenceCriteria::default();
    for method in METHODS {
        let s = spec(method);
        let expected_tensor =
            crossover_contrast(&design, &plan_values(&batch, &s, MetricId::AucLast, false));
        let expected_reference =
            crossover_contrast(&design, &plan_values(&batch, &s, MetricId::AucLast, true));
        let tensor =
            evaluate_bioequivalence(&te(), &batch, &design, &criteria, MetricId::AucLast, &s)
                .unwrap();
        let reference = evaluate_bioequivalence_reference(
            &re(),
            &batch,
            &design,
            &criteria,
            MetricId::AucLast,
            &s,
        )
        .unwrap();
        assert!(
            (tensor.log_difference - expected_tensor).abs() < 1e-12,
            "{method:?} tensor BE vs calculate"
        );
        assert!(
            (reference.log_difference - expected_reference).abs() < 1e-12,
            "{method:?} reference BE vs calculate"
        );
        assert!((tensor.log_difference - reference.log_difference).abs() < 1e-9);
        assert!((tensor.se_log_difference - reference.se_log_difference).abs() < 1e-9);
        assert_eq!(tensor.degrees_of_freedom, reference.degrees_of_freedom);
    }
}

#[test]
fn be_result_depends_on_the_integration_rule() {
    let (batch, design) = crossover(16, 1.05);
    let criteria = BioequivalenceCriteria::default();
    let gmr = |method| {
        evaluate_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            MetricId::AucLast,
            &spec(method),
        )
        .unwrap()
        .geometric_mean_ratio
    };
    assert!(
        (gmr(IntegrationMethod::Linear) - gmr(IntegrationMethod::LinearUpLogDown)).abs() > 1e-6
    );
    assert!(
        (gmr(IntegrationMethod::LogDown) - gmr(IntegrationMethod::LinearUpLogDown)).abs() > 1e-6
    );
}

#[test]
fn cmax_is_unaffected_by_the_integration_rule() {
    let (batch, design) = crossover(16, 1.05);
    let criteria = BioequivalenceCriteria::default();
    let gmr = |method| {
        evaluate_bioequivalence(
            &te(),
            &batch,
            &design,
            &criteria,
            MetricId::Cmax,
            &spec(method),
        )
        .unwrap()
        .geometric_mean_ratio
    };
    assert_eq!(
        gmr(IntegrationMethod::Linear),
        gmr(IntegrationMethod::LinearUpLogDown)
    );
}

#[test]
fn unsupported_metrics_are_rejected_not_silently_computed_as_auclast() {
    let (batch, design) = crossover(8, 1.0);
    let criteria = BioequivalenceCriteria::default();
    let s = ExposureSpec::default();
    let err = evaluate_bioequivalence(&te(), &batch, &design, &criteria, MetricId::AucInfObs, &s)
        .unwrap_err();
    assert!(err.contains("cmax and auclast"), "{err}");
    let err = evaluate_bioequivalence_reference(
        &re(),
        &batch,
        &design,
        &criteria,
        MetricId::AucInfObs,
        &s,
    )
    .unwrap_err();
    assert!(err.contains("cmax and auclast"), "{err}");
    let err =
        compute_metric_sensitivity_and_loto(&te(), &batch, MetricId::LambdaZ, &s).unwrap_err();
    assert!(err.contains("auclast"), "{err}");
}

/// Marks an interior BLQ cell, a missing cell and an excluded cell in a few profiles.
fn with_blq_and_gaps(batch: &mut BatchInput) {
    let lloq = Array2::from_elem(batch.concentration.dim(), 1.0);
    batch.lloq = Some(lloq);
    for (p, t) in [(0, 8), (3, 9), (5, 9), (6, 8)] {
        batch.blq[[p, t]] = true;
        batch.observed[[p, t]] = false;
    }
    batch.blq[[2, 0]] = true; // predose BLQ
    batch.observed[[2, 0]] = false;
    batch.missing[[1, 4]] = true;
    batch.observed[[1, 4]] = false;
    batch.excluded[[4, 5]] = true;
}

#[test]
fn blq_and_missingness_policies_flow_through_be_like_calculate() {
    let (mut batch, design) = crossover(16, 1.05);
    with_blq_and_gaps(&mut batch);
    let criteria = BioequivalenceCriteria::default();
    for missingness in [
        MissingnessPolicy::ExcludeAndBridge,
        MissingnessPolicy::ExcludeNoBridge,
    ] {
        for postdose in [BlqSubstitution::Exclude, BlqSubstitution::HalfLloq] {
            for method in METHODS {
                let s = ExposureSpec {
                    integration: IntegrationPolicy {
                        method,
                        ..IntegrationPolicy::default()
                    },
                    blq: BlqPolicy {
                        predose: BlqSubstitution::Zero,
                        postdose,
                        terminal: postdose,
                    },
                    missingness,
                };
                let expected =
                    crossover_contrast(&design, &plan_values(&batch, &s, MetricId::AucLast, false));
                let tensor = evaluate_bioequivalence(
                    &te(),
                    &batch,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &s,
                )
                .unwrap();
                let reference = evaluate_bioequivalence_reference(
                    &re(),
                    &batch,
                    &design,
                    &criteria,
                    MetricId::AucLast,
                    &s,
                )
                .unwrap();
                let label = format!("{method:?}/{missingness:?}/{postdose:?}");
                assert!((tensor.log_difference - expected).abs() < 1e-12, "{label}");
                assert!(
                    (tensor.log_difference - reference.log_difference).abs() < 1e-9,
                    "{label}"
                );
            }
        }
    }
}

#[test]
fn joint_be_uses_the_same_exposure_policy() {
    let (batch, design) = crossover(24, 1.02);
    let criteria = BioequivalenceCriteria::default();
    let joint_default =
        evaluate_joint_bioequivalence(&te(), &batch, &design, &criteria, &ExposureSpec::default());
    let joint_linear = evaluate_joint_bioequivalence(
        &te(),
        &batch,
        &design,
        &criteria,
        &spec(IntegrationMethod::Linear),
    );
    // Both succeed on non-degenerate data and the exposure rule changes the AUC leg.
    let (d, l) = (joint_default.unwrap(), joint_linear.unwrap());
    assert!((d.hotelling_f_stat - l.hotelling_f_stat).abs() > 1e-9);
}

#[test]
fn decision_sensitivity_matches_finite_differences_for_every_method() {
    let (batch, design) = crossover(12, 1.05);
    let criteria = BioequivalenceCriteria::default();
    let eps = 1e-6;
    for method in METHODS {
        let s = spec(method);
        let report =
            compute_decision_sensitivity(&te(), &batch, &design, &criteria, MetricId::AucLast, &s)
                .unwrap();
        let eval = |b: &BatchInput| {
            evaluate_bioequivalence(&te(), b, &design, &criteria, MetricId::AucLast, &s).unwrap()
        };
        let width = |b: &BatchInput| {
            let e = eval(b);
            e.ci_upper - e.ci_lower
        };
        for (p, t) in [(0, 2), (3, 4), (7, 6), (10, 8), (5, 5)] {
            let (mut up, mut dn) = (batch.clone(), batch.clone());
            up.concentration[[p, t]] += eps;
            dn.concentration[[p, t]] -= eps;
            let fd_gmr =
                (eval(&up).geometric_mean_ratio - eval(&dn).geometric_mean_ratio) / (2.0 * eps);
            let fd_width = (width(&up) - width(&dn)) / (2.0 * eps);
            let an_gmr = report.d_gmr_d_conc[[p, t]];
            let an_width = report.d_ci_width_d_conc[[p, t]];
            assert!(
                (fd_gmr - an_gmr).abs() < 1e-6 * (1.0 + an_gmr.abs()),
                "{method:?} ({p},{t}) gmr: fd {fd_gmr} vs {an_gmr}"
            );
            assert!(
                (fd_width - an_width).abs() < 1e-5 * (1.0 + an_width.abs()),
                "{method:?} ({p},{t}) width: fd {fd_width} vs {an_width}"
            );
        }
    }
}

#[test]
fn decision_sensitivity_rejects_non_2x2_designs() {
    let (batch, mut design) = crossover(8, 1.0);
    design.design_type = CrossoverDesignType::Parallel;
    let err = compute_decision_sensitivity(
        &te(),
        &batch,
        &design,
        &BioequivalenceCriteria::default(),
        MetricId::AucLast,
        &ExposureSpec::default(),
    )
    .unwrap_err();
    assert!(err.contains("2x2"), "{err}");
}

#[test]
fn outlier_sensitivity_and_loto_agree_between_engines_for_every_method_and_policy() {
    let (mut batch, _) = crossover(8, 1.0);
    with_blq_and_gaps(&mut batch);
    for missingness in [
        MissingnessPolicy::ExcludeAndBridge,
        MissingnessPolicy::ExcludeNoBridge,
    ] {
        for method in METHODS {
            let s = ExposureSpec {
                missingness,
                ..spec(method)
            };
            let label = format!("{method:?}/{missingness:?}");
            for metric in [MetricId::AucLast, MetricId::Cmax, MetricId::Tmax] {
                let t = compute_metric_sensitivity_and_loto(&te(), &batch, metric, &s).unwrap();
                let r = compute_metric_sensitivity_and_loto_reference(&re(), &batch, metric, &s)
                    .unwrap();
                for (a, b) in t.point_derivatives.iter().zip(r.point_derivatives.iter()) {
                    assert!(
                        (a - b).abs() < 1e-8 * (1.0 + a.abs()),
                        "{label} {metric:?} deriv"
                    );
                }
                for (a, b) in t.loto_delta_impacts.iter().zip(r.loto_delta_impacts.iter()) {
                    assert!(
                        (a - b).abs() < 1e-8 * (1.0 + a.abs()),
                        "{label} {metric:?} loto"
                    );
                }
                assert_eq!(
                    t.max_leverage_time_indices, r.max_leverage_time_indices,
                    "{label}"
                );
            }
            let t = compute_cohort_mean_sensitivity(&te(), &batch, MetricId::AucLast, &s).unwrap();
            let r = compute_cohort_mean_sensitivity_reference(&re(), &batch, MetricId::AucLast, &s)
                .unwrap();
            assert!(
                (t.cohort_mean - r.cohort_mean).abs() < 1e-9 * t.cohort_mean,
                "{label}"
            );
            for (a, b) in t.d_mean_d_conc.iter().zip(r.d_mean_d_conc.iter()) {
                assert!((a - b).abs() < 1e-8 * (1.0 + a.abs()), "{label} cohort");
            }
            let t =
                detect_trajectory_outliers(&te(), &batch, 0.8, OutlierScale::Identity, &s).unwrap();
            let r = detect_trajectory_outliers_reference(
                &re(),
                &batch,
                0.8,
                OutlierScale::Identity,
                &s,
            )
            .unwrap();
            for (a, b) in t.max_loto_auc_swing.iter().zip(&r.max_loto_auc_swing) {
                assert!((a - b).abs() < 1e-8 * (1.0 + a.abs()), "{label} swing");
            }
        }
    }
}

#[test]
fn outlier_derivative_matches_finite_difference_of_calculate_auclast() {
    let (batch, _) = crossover(6, 1.0);
    let eps = 1e-6;
    for method in METHODS {
        let s = spec(method);
        let sens =
            compute_metric_sensitivity_and_loto(&te(), &batch, MetricId::AucLast, &s).unwrap();
        for (p, t) in [(0, 3), (2, 5), (4, 7), (9, 2)] {
            let (mut up, mut dn) = (batch.clone(), batch.clone());
            up.concentration[[p, t]] += eps;
            dn.concentration[[p, t]] -= eps;
            let fd = (plan_values(&up, &s, MetricId::AucLast, false)[p]
                - plan_values(&dn, &s, MetricId::AucLast, false)[p])
                / (2.0 * eps);
            let an = sens.point_derivatives[[p, t]];
            assert!(
                (fd - an).abs() < 1e-6 * (1.0 + an.abs()),
                "{method:?} ({p},{t}): {fd} vs {an}"
            );
        }
    }
}

#[test]
fn crossover_delta_screen_agrees_between_engines_and_follows_the_rule() {
    let (batch, design) = crossover(12, 1.05);
    let rules = [PointOutlierRule::ZScore { threshold: 2.0 }];
    let run = |method| {
        let s = spec(method);
        let t =
            screen_crossover_delta_outliers(&te(), &batch, &design, MetricId::AucLast, &rules, &s)
                .unwrap();
        let r = screen_crossover_delta_outliers_reference(
            &re(),
            &batch,
            &design,
            MetricId::AucLast,
            &rules,
            &s,
        )
        .unwrap();
        for (a, b) in t.subject_deltas.iter().zip(&r.subject_deltas) {
            assert!((a - b).abs() < 1e-10, "{method:?}");
        }
        t.subject_deltas
    };
    let linear = run(IntegrationMethod::Linear);
    let hybrid = run(IntegrationMethod::LinearUpLogDown);
    assert!(linear
        .iter()
        .zip(&hybrid)
        .any(|(a, b)| (a - b).abs() > 1e-6));
    let log = run(IntegrationMethod::LogDown);
    assert!(log.iter().zip(&hybrid).any(|(a, b)| (a - b).abs() > 1e-6));
}
