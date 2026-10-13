//! Chunking differential testing suite.
//!
//! Verifies that partitioning profile batches by memory budget or explicit chunk size
//! produces results mathematically and structurally identical to unbounded monolithic
//! whole-batch execution across all engines, metrics, and models.

use opnca_backend_ndarray::NdarrayBackend;
use opnca_io::gather::{self, CensoredOutputPolicy};
use opnca_io::input::RawColumns;
use opnca_likelihood::{CensoredTerminalConfig, LikelihoodCriterion};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{MetricId, MetricResult};

fn sample_raw_columns() -> RawColumns {
    let mut ids = Vec::new();
    let mut actual_time = Vec::new();
    let mut concentration = Vec::new();
    let mut dose = Vec::new();
    let mut route = Vec::new();
    let mut blq = Vec::new();
    let mut missing = Vec::new();
    let mut excluded = Vec::new();

    let n_profiles = 12;
    let times = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0];

    for p in 0..n_profiles {
        let pid = format!("SUBJ_{:03}", p + 1);
        let dose_val = 100.0 * (p as f64 + 1.0);
        let route_val = if p % 2 == 0 { "iv" } else { "extravascular" };
        let k_el = 0.1 + 0.02 * (p as f64);
        let c0 = 50.0 + 5.0 * (p as f64);

        for &t in &times {
            ids.push(pid.clone());
            actual_time.push(t + 0.01 * (p as f64));
            let true_c = if route_val == "iv" {
                c0 * (-k_el * t).exp()
            } else {
                c0 * ((-k_el * t).exp() - (-2.0 * t).exp())
            };
            let conc_val = (true_c + 0.1 * (p as f64)).max(0.0);
            let is_blq = t == 0.0 && route_val != "iv";
            let is_missing = p == 3 && (t - 4.0).abs() < 1e-4;

            concentration.push(if is_missing { 0.0 } else { conc_val });
            dose.push(dose_val);
            route.push(route_val.to_string());
            blq.push(is_blq);
            missing.push(is_missing);
            excluded.push(false);
        }
    }

    RawColumns {
        ids,
        actual_time,
        nominal_time: None,
        concentration,
        dose,
        route,
        infusion_duration: None,
        lloq: Some(vec![0.5; n_profiles * times.len()]),
        blq: Some(blq),
        missing: Some(missing),
        excluded: Some(excluded),
        interval: None,
    }
}

fn standard_metrics() -> Vec<MetricId> {
    vec![
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Cmin,
        MetricId::Tmin,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::AucLast,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::AucInfPred,
        MetricId::AumcInfObs,
        MetricId::AumcInfPred,
        MetricId::Cl,
        MetricId::Vz,
        MetricId::ClOverF,
        MetricId::VzOverF,
        MetricId::MrtInf,
    ]
}

fn assert_results_identical(
    baseline: &[Vec<MetricResult>],
    candidate: &[Vec<MetricResult>],
    context: &str,
) {
    assert_eq!(
        baseline.len(),
        candidate.len(),
        "{context}: profile count mismatch"
    );
    for (p_idx, (b_row, c_row)) in baseline.iter().zip(candidate.iter()).enumerate() {
        assert_eq!(
            b_row.len(),
            c_row.len(),
            "{context}: profile {p_idx} metric result count mismatch"
        );
        for (m_idx, (b_res, c_res)) in b_row.iter().zip(c_row.iter()).enumerate() {
            assert_eq!(
                b_res.metric, c_res.metric,
                "{context}: profile {p_idx} metric {m_idx} id mismatch"
            );
            assert_eq!(
                b_res.estimand, c_res.estimand,
                "{context}: profile {p_idx} metric {m_idx} estimand mismatch"
            );
            assert_eq!(
                b_res.status, c_res.status,
                "{context}: profile {p_idx} metric {m_idx} status mismatch"
            );
            assert_eq!(
                b_res.flags, c_res.flags,
                "{context}: profile {p_idx} metric {m_idx} flags mismatch"
            );
            assert_eq!(
                b_res.unit, c_res.unit,
                "{context}: profile {p_idx} metric {m_idx} unit mismatch"
            );

            match (b_res.value, c_res.value) {
                (Some(bv), Some(cv)) => {
                    assert_eq!(
                        bv.to_bits(),
                        cv.to_bits(),
                        "{context}: profile {p_idx} metric {:?} value mismatch ({bv} vs {cv})",
                        b_res.metric
                    );
                }
                (None, None) => {}
                _ => panic!(
                    "{context}: profile {p_idx} metric {:?} value presence mismatch ({:?} vs {:?})",
                    b_res.metric, b_res.value, c_res.value
                ),
            }
        }
    }
}

#[test]
fn tensor_engine_chunked_execution_matches_unlimited() {
    let cols = sample_raw_columns();
    let metrics = standard_metrics();
    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let engine = TensorEngine::new(NdarrayBackend);

    // Monolithic baseline (unlimited memory)
    let baseline = gather::gather_tensor_chunked(
        &engine,
        &cols,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        &MemoryPolicy::unlimited(),
    )
    .expect("baseline calculation failed");

    // Chunk size variations: 1, 2, 3, 5, 7, 12, 100
    let chunk_sizes = [1, 2, 3, 5, 7, 12, 100];
    for &chunk_size in &chunk_sizes {
        let mem = MemoryPolicy::with_chunk_size(chunk_size);
        let candidate = gather::gather_tensor_chunked(
            &engine,
            &cols,
            &metrics,
            &integration,
            &terminal,
            &route,
            &blq,
            missingness,
            &mem,
        )
        .unwrap_or_else(|e| panic!("chunked calculation with size {chunk_size} failed: {e}"));

        assert_results_identical(
            &baseline,
            &candidate,
            &format!("TensorEngine chunk_size={chunk_size}"),
        );
    }
}

#[test]
fn reference_engine_chunked_execution_matches_unlimited() {
    let cols = sample_raw_columns();
    let metrics = standard_metrics();
    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);

    let baseline = gather::gather_reference_chunked(
        &engine,
        &cols,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        "reference:rolling",
        &MemoryPolicy::unlimited(),
    )
    .expect("reference baseline calculation failed");

    for &chunk_size in &[1, 2, 4, 7, 12, 50] {
        let mem = MemoryPolicy::with_chunk_size(chunk_size);
        let candidate = gather::gather_reference_chunked(
            &engine,
            &cols,
            &metrics,
            &integration,
            &terminal,
            &route,
            &blq,
            missingness,
            "reference:rolling",
            &mem,
        )
        .unwrap_or_else(|e| panic!("reference chunk size {chunk_size} failed: {e}"));

        assert_results_identical(
            &baseline,
            &candidate,
            &format!("ReferenceEngine chunk_size={chunk_size}"),
        );
    }
}

#[test]
fn censored_likelihood_chunked_execution_matches_unlimited() {
    let cols = sample_raw_columns();
    let metrics = vec![
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::PctAucExtrapolated,
    ];
    let integration = IntegrationPolicy {
        method: IntegrationMethod::LinearUpLogDown,
        bridge_missing: true,
        actual_time_required: true,
        aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
        iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
    };
    let terminal = TerminalSelectionPolicy {
        min_points: 3,
        adjusted_r2_tolerance: 1e-4,
        exclude_tmax: false,
        require_positive_lambda: true,
        min_adjusted_r2: None,
        min_half_life_span: None,
        max_auc_extrapolated_pct: None,
        estimator: TerminalEstimator::Ols,
        compatibility: CompatibilityMode::Pknca,
    };
    let route = RoutePolicy {
        require_identifiable_systemic_volume: true,
    };
    let blq = BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    };
    let missingness = MissingnessPolicy::ExcludeAndBridge;

    let defaults = CensoredTerminalConfig::default();
    let censored_policy = CensoredOutputPolicy {
        config: CensoredTerminalConfig {
            shortlist_size: 3,
            tile_size: 2,
            min_observed: 3,
            exclude_tmax: false,
            criterion: LikelihoodCriterion::Bic,
            ..defaults
        },
        include_observed_only: true,
    };

    let engine = TensorEngine::new(NdarrayBackend);

    let baseline = gather::gather_tensor_censored_chunked(
        &engine,
        &cols,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        &censored_policy,
        &MemoryPolicy::unlimited(),
    )
    .expect("censored baseline calculation failed");

    for &chunk_size in &[1, 2, 4, 12] {
        let mem = MemoryPolicy::with_chunk_size(chunk_size);
        let candidate = gather::gather_tensor_censored_chunked(
            &engine,
            &cols,
            &metrics,
            &integration,
            &terminal,
            &route,
            &blq,
            missingness,
            &censored_policy,
            &mem,
        )
        .unwrap_or_else(|e| panic!("censored chunk size {chunk_size} failed: {e}"));

        assert_results_identical(
            &baseline,
            &candidate,
            &format!("CensoredLikelihood chunk_size={chunk_size}"),
        );
    }
}
