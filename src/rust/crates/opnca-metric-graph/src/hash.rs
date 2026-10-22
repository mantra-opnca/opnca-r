//! Deterministic execution plan hashing (spec §11.6, §11.11, §13.7).

use ndarray::Array2;
use opnca_policy::{
    BlqPolicy, DiagnosticPolicy, ExecutionPlan, IntegrationPolicy, IntervalPolicy,
    MissingnessPolicy, NumericalPolicy, RoutePolicy, TerminalSelectionPolicy,
};
use opnca_types::{BatchInput, MetricId};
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

/// Deterministic SHA-256 of an engine input batch, taken before any policy is applied.
///
/// Covers the concentration, actual-time, nominal-time and quantification-limit tensors
/// (shape and IEEE-754 bit patterns, in row-major order), the five observation-state
/// masks, and the profile metadata (identifiers, dose, route, infusion duration,
/// interval bounds, urine data, first-dose join, units). Values in structural padding
/// cells are hashed as zero, so the same data hash alike whether a loader pads with
/// zero or NaN. Together with [`compute_plan_hash`], which covers the calculation
/// specification only, this identifies what was calculated and on what.
pub fn compute_input_hash(batch: &BatchInput) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"opnca-input/v1");
    let structural = &batch.structural;
    let floats = |hasher: &mut Sha256, name: &str, tensor: Option<&Array2<f64>>| {
        hasher.update(name.as_bytes());
        match tensor {
            None => hasher.update([0u8]),
            Some(t) => {
                hasher.update([1u8]);
                hasher.update((t.nrows() as u64).to_le_bytes());
                hasher.update((t.ncols() as u64).to_le_bytes());
                for ((i, j), v) in t.indexed_iter() {
                    let masked = structural.get((i, j)).copied().unwrap_or(false);
                    let value = if masked { 0.0 } else { *v };
                    hasher.update(value.to_bits().to_le_bytes());
                }
            }
        }
    };
    floats(&mut hasher, "concentration", Some(&batch.concentration));
    floats(&mut hasher, "actual_time", Some(&batch.actual_time));
    floats(&mut hasher, "nominal_time", batch.nominal_time.as_ref());
    floats(&mut hasher, "lloq", batch.lloq.as_ref());
    for (name, mask) in [
        ("structural", &batch.structural),
        ("observed", &batch.observed),
        ("blq", &batch.blq),
        ("missing", &batch.missing),
        ("excluded", &batch.excluded),
    ] {
        hasher.update(name.as_bytes());
        hasher.update((mask.nrows() as u64).to_le_bytes());
        hasher.update((mask.ncols() as u64).to_le_bytes());
        for v in mask.iter() {
            hasher.update([u8::from(*v)]);
        }
    }
    hasher.update(b"metadata");
    let metadata = serde_json::to_string(&batch.metadata).unwrap_or_default();
    hasher.update(metadata.as_bytes());
    format!("{:x}", hasher.finalize())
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
