//! Deterministic execution plan hashing (spec §11.6, §11.11, §13.7).

use opnca_policy::{
    BlqPolicy, DiagnosticPolicy, ExecutionPlan, IntegrationPolicy, IntervalPolicy,
    MissingnessPolicy, NumericalPolicy, RoutePolicy, TerminalSelectionPolicy,
};
use opnca_types::MetricId;
use sha2::{Digest, Sha256};

/// Compute a deterministic 64-character hex SHA-256 hash of an [`ExecutionPlan`]
/// for embedding in output provenance (spec §11.6, §11.11).
pub fn compute_plan_hash(plan: &ExecutionPlan) -> String {
    let mut hasher = Sha256::new();
    let json = serde_json::to_string(plan).unwrap_or_else(|_| format!("{:?}", plan));
    hasher.update(json.as_bytes());
    let result = hasher.finalize();
    format!("{result:x}")
}

/// Compute a plan hash incorporating engine and backend metadata.
pub fn compute_plan_hash_with_engine(
    plan: &ExecutionPlan,
    engine_name: &str,
    backend_name: &str,
) -> String {
    let mut hasher = Sha256::new();
    let base_hash = compute_plan_hash(plan);
    hasher.update(base_hash.as_bytes());
    hasher.update(b":");
    hasher.update(engine_name.as_bytes());
    hasher.update(b":");
    hasher.update(backend_name.as_bytes());
    let result = hasher.finalize();
    format!("{result:x}")
}

/// Build an [`ExecutionPlan`] from individual policy components and compute its hash.
#[allow(clippy::too_many_arguments)]
pub fn hash_from_components(
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> String {
    let plan = ExecutionPlan {
        metrics: metrics.to_vec(),
        integration: *integration,
        terminal: *terminal,
        missingness,
        blq: *blq,
        interval: IntervalPolicy {
            out_of_support: opnca_policy::OutOfSupportPolicy::Reject,
        },
        route: *route,
        numerical: NumericalPolicy {
            time_origin_centering: true,
            deterministic_reduction: true,
        },
        diagnostics: DiagnosticPolicy {
            include_terminal_candidates: false,
            include_rejection_reasons: false,
        },
        // `hash_from_components`'s callers (censored/imputed provenance
        // hashing) always run the default fused exposure path today.
        exposure_strategy: opnca_policy::ExposureStrategy::default(),
    };
    compute_plan_hash(&plan)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_policy::{
        BlqSubstitution, CompatibilityMode, IntegrationMethod, OutOfSupportPolicy,
        TerminalEstimator,
    };

    fn test_plan() -> ExecutionPlan {
        ExecutionPlan {
            metrics: vec![MetricId::Cmax, MetricId::AucLast, MetricId::LambdaZ],
            integration: IntegrationPolicy {
                method: IntegrationMethod::LinearUpLogDown,
                bridge_missing: true,
                actual_time_required: true,
                aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
                iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
            },
            terminal: TerminalSelectionPolicy {
                min_points: 3,
                adjusted_r2_tolerance: 1e-4,
                exclude_tmax: true,
                require_positive_lambda: true,
                min_adjusted_r2: Some(0.90),
                min_half_life_span: None,
                max_auc_extrapolated_pct: None,
                estimator: TerminalEstimator::Ols,
                compatibility: CompatibilityMode::Pknca,
            },
            missingness: MissingnessPolicy::ExcludeAndBridge,
            blq: BlqPolicy {
                predose: BlqSubstitution::Zero,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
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
                include_terminal_candidates: true,
                include_rejection_reasons: true,
            },
            exposure_strategy: opnca_policy::ExposureStrategy::default(),
        }
    }

    #[test]
    fn plan_hash_is_deterministic_64_hex_chars() {
        let plan = test_plan();
        let hash1 = compute_plan_hash(&plan);
        let hash2 = compute_plan_hash(&plan);
        assert_eq!(hash1, hash2);
        assert_eq!(hash1.len(), 64);
        assert!(hash1.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn plan_hash_differs_when_plan_changes() {
        let mut plan1 = test_plan();
        let mut plan2 = test_plan();
        plan2.metrics.push(MetricId::Cl);
        assert_ne!(compute_plan_hash(&plan1), compute_plan_hash(&plan2));

        plan1.integration.method = IntegrationMethod::Linear;
        assert_ne!(compute_plan_hash(&plan1), compute_plan_hash(&plan2));
    }
}
