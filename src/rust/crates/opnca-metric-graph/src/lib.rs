//! Execution planner and metric dependency graph for pharmacokinetic Noncompartmental Analysis
//! (spec §6.1, §10.1, §11.5, §11.6).
//!
//! This crate provides:
//! - [`OperatorNode`]: The computational stages of the NCA operator graph.
//! - [`MetricGraph`]: The DAG dependency analyzer and execution scheduler that determines the minimal
//!   set of operator nodes required for any requested metric set, eliminating redundant computation.
//! - [`compute_plan_hash`]: Deterministic execution plan hashing embedded in output provenance.
//! - [`NcaEngine`]: The unified execution engine trait implemented for both tensor and reference engines.
//! - [`execute_tensor_plan`] and [`execute_reference_plan`]: Planned execution dispatchers that evaluate
//!   only required nodes and assemble profile results.

pub mod engine;
pub mod error;
pub mod execute;
pub mod graph;
pub mod hash;
pub mod nodes;

pub use engine::NcaEngine;
pub use error::GraphError;
pub use execute::{execute_reference_plan, execute_tensor_plan, unit_for};
pub use graph::{ExecutionSchedule, GraphExplanation, MetricGraph, NodeExplanation};
pub use hash::{
    compute_input_hash, compute_plan_hash, compute_plan_hash_with_engine, hash_from_components,
};
pub use nodes::{
    direct_prerequisites_for_metric, is_supported, primary_node_for_metric, OperatorNode,
};

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{
        BlqPolicy, BlqSubstitution, CompatibilityMode, DiagnosticPolicy, ExecutionPlan,
        IntegrationMethod, IntegrationPolicy, IntervalPolicy, MissingnessPolicy, NumericalPolicy,
        OutOfSupportPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
    };
    use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
    use opnca_tensor_engine::TensorEngine;
    use opnca_types::{
        AxisLayout, BatchInput, BatchMetadata, MetricId, ProfileId, ResultStatus, Route,
        UnitSpecification,
    };

    fn sample_batch() -> BatchInput {
        BatchInput {
            concentration: array![[10.0, 8.0, 4.0, 2.0, 1.0]],
            actual_time: array![[0.0, 1.0, 2.0, 4.0, 8.0]],
            nominal_time: None,
            structural: array![[false, false, false, false, false]],
            observed: array![[true, true, true, true, true]],
            blq: array![[false, false, false, false, false]],
            missing: array![[false, false, false, false, false]],
            excluded: array![[false, false, false, false, false]],
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("SUBJ-1".into())],
                dose: array![[100.0]],
                route: vec![Route::IntravenousBolus],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "mg/L".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    #[test]
    fn input_hash_is_stable_and_sensitive_to_data_only() {
        let batch = sample_batch();
        let hash = compute_input_hash(&batch);
        assert_eq!(hash.len(), 64);
        assert_eq!(hash, compute_input_hash(&sample_batch()));

        let mut changed = sample_batch();
        changed.concentration[[0, 2]] = 4.0000001;
        assert_ne!(hash, compute_input_hash(&changed));

        let mut flagged = sample_batch();
        flagged.blq[[0, 4]] = true;
        assert_ne!(hash, compute_input_hash(&flagged));

        let mut renamed = sample_batch();
        renamed.metadata.profile_ids[0] = ProfileId("SUBJ-2".into());
        assert_ne!(hash, compute_input_hash(&renamed));
    }

    #[test]
    fn input_hash_ignores_values_in_structural_padding() {
        let mut zero_padded = sample_batch();
        zero_padded.structural[[0, 4]] = true;
        zero_padded.concentration[[0, 4]] = 0.0;
        zero_padded.actual_time[[0, 4]] = 0.0;
        let mut nan_padded = zero_padded.clone();
        nan_padded.concentration[[0, 4]] = f64::NAN;
        nan_padded.actual_time[[0, 4]] = f64::NAN;
        assert_eq!(
            compute_input_hash(&zero_padded),
            compute_input_hash(&nan_padded)
        );
    }

    #[test]
    fn both_engines_carry_the_same_plan_and_input_hash() {
        let batch = sample_batch();
        let plan = sample_plan(vec![MetricId::Cmax, MetricId::AucLast]);
        let tensor = TensorEngine::new(NdarrayBackend)
            .execute(&batch, &plan)
            .unwrap();
        let reference = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
            .execute(&batch, &plan)
            .unwrap();
        let expected = compute_input_hash(&batch);
        for row in tensor.iter().chain(reference.iter()) {
            for result in row {
                assert_eq!(
                    result.provenance.input_hash.as_deref(),
                    Some(expected.as_str())
                );
                assert_eq!(
                    result.provenance.plan_hash,
                    tensor[0][0].provenance.plan_hash
                );
            }
        }
    }

    #[test]
    fn dose_normalised_units_carry_the_dose_unit() {
        let batch = sample_batch();
        assert_eq!(unit_for(MetricId::Cmax, &batch), "mg/L");
        assert_eq!(unit_for(MetricId::CmaxDoseNormalized, &batch), "mg/L/mg");
        assert_eq!(unit_for(MetricId::AucLast, &batch), "mg/L*h");
        assert_eq!(
            unit_for(MetricId::AucLastDoseNormalized, &batch),
            "mg/L*h/mg"
        );
    }

    /// Every `MetricId`. Pair with `expected_unit`, whose exhaustive `match` (no wildcard)
    /// stops compiling when a variant is added, so a new metric must state its unit here.
    const ALL_METRICS: [MetricId; 38] = [
        MetricId::Cmax,
        MetricId::Tmax,
        MetricId::Cmin,
        MetricId::Tmin,
        MetricId::Clast,
        MetricId::Tlast,
        MetricId::C0,
        MetricId::Tlag,
        MetricId::AucLast,
        MetricId::AucPartial,
        MetricId::AucTau,
        MetricId::AumcLast,
        MetricId::LambdaZ,
        MetricId::HalfLife,
        MetricId::AucInfObs,
        MetricId::AucInfPred,
        MetricId::PctAucExtrapolated,
        MetricId::AumcInfObs,
        MetricId::AumcInfPred,
        MetricId::TerminalSpan,
        MetricId::NumberTerminalHalfLives,
        MetricId::Cl,
        MetricId::Vz,
        MetricId::ClOverF,
        MetricId::VzOverF,
        MetricId::MrtInf,
        MetricId::Vss,
        MetricId::MrtSystem,
        MetricId::Cavgss,
        MetricId::FluctuationPct,
        MetricId::SwingPct,
        MetricId::PeakTroughRatio,
        MetricId::RaccAuc,
        MetricId::AmountExcreted,
        MetricId::FractionExcreted,
        MetricId::RenalClearance,
        MetricId::CmaxDoseNormalized,
        MetricId::AucLastDoseNormalized,
    ];

    /// The issue-71 unit patterns, written independently of `unit_for`.
    fn expected_unit(metric: MetricId, c: &str, t: &str, d: &str) -> String {
        use MetricId::*;
        match metric {
            Cmax | Cmin | Clast | C0 | Cavgss => c.to_string(),
            Tmax | Tmin | Tlast | Tlag | HalfLife | TerminalSpan | MrtInf | MrtSystem => {
                t.to_string()
            }
            AucLast | AucPartial | AucTau | AucInfObs | AucInfPred => format!("{c}*{t}"),
            AumcLast | AumcInfObs | AumcInfPred => format!("{c}*{t}^2"),
            LambdaZ => format!("1/{t}"),
            Cl | ClOverF | RenalClearance => format!("{d}/({c}*{t})"),
            Vz | VzOverF | Vss => format!("{d}/{c}"),
            CmaxDoseNormalized => format!("{c}/{d}"),
            AucLastDoseNormalized => format!("{c}*{t}/{d}"),
            PctAucExtrapolated | FluctuationPct | SwingPct => "%".to_string(),
            AmountExcreted => d.to_string(),
            PeakTroughRatio | RaccAuc | FractionExcreted | NumberTerminalHalfLives => String::new(),
        }
    }

    fn batch_with_units(c: &str, t: &str, d: &str) -> BatchInput {
        let mut batch = sample_batch();
        batch.metadata.units = UnitSpecification::new(c, t, d).unwrap();
        batch
    }

    #[test]
    fn unit_for_covers_every_metric_for_default_and_custom_labels() {
        let mut seen = std::collections::HashSet::new();
        for metric in ALL_METRICS {
            assert!(
                seen.insert(format!("{metric:?}")),
                "{metric:?} listed twice"
            );
        }
        assert_eq!(seen.len(), 38);
        for (c, t, d) in [
            ("ng/mL", "h", "mg"),
            ("µg/L", "min", "mg/kg"),
            ("nmol/L", "day", "µg/kg"),
        ] {
            let batch = batch_with_units(c, t, d);
            for metric in ALL_METRICS {
                assert_eq!(
                    unit_for(metric, &batch),
                    expected_unit(metric, c, t, d),
                    "{metric:?} with ({c}, {t}, {d})"
                );
            }
        }
    }

    #[test]
    fn unit_for_default_strings_are_unchanged() {
        let batch = batch_with_units("ng/mL", "h", "mg");
        for (metric, expected) in [
            (MetricId::Cmax, "ng/mL"),
            (MetricId::AucLast, "ng/mL*h"),
            (MetricId::AumcLast, "ng/mL*h^2"),
            (MetricId::LambdaZ, "1/h"),
            (MetricId::Cl, "mg/(ng/mL*h)"),
            (MetricId::Vz, "mg/ng/mL"),
            (MetricId::C0, "ng/mL"),
            (MetricId::Tlag, "h"),
            (MetricId::AucPartial, "ng/mL*h"),
            (MetricId::PctAucExtrapolated, "%"),
            (MetricId::FractionExcreted, ""),
        ] {
            assert_eq!(unit_for(metric, &batch), expected, "{metric:?}");
        }
    }

    #[test]
    fn labels_change_input_hash_but_not_plan_hash_or_numbers() {
        let default = batch_with_units("ng/mL", "h", "mg");
        let custom = batch_with_units("nmol/L", "day", "µg/kg");
        assert_ne!(compute_input_hash(&default), compute_input_hash(&custom));
        // Whitespace around a label is trimmed before it is stored, so it cannot fork the hash.
        assert_eq!(
            compute_input_hash(&custom),
            compute_input_hash(&batch_with_units(" nmol/L ", "day ", " µg/kg"))
        );

        let plan = sample_plan(vec![MetricId::Cmax, MetricId::AucLast, MetricId::Tmax]);
        let on = |batch: &BatchInput| {
            let tensor = TensorEngine::new(NdarrayBackend)
                .execute(batch, &plan)
                .unwrap();
            let reference =
                ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
                    .execute(batch, &plan)
                    .unwrap();
            let refit = ReferenceEngine::new(ReferenceTerminalMode::RefitEachSuffix)
                .execute(batch, &plan)
                .unwrap();
            (tensor, reference, refit)
        };
        let (td, rd, fd) = on(&default);
        let (tc, rc, fc) = on(&custom);
        for (d_rows, c_rows) in [(&td, &tc), (&rd, &rc), (&fd, &fc)] {
            for (d, c) in d_rows.iter().flatten().zip(c_rows.iter().flatten()) {
                assert_eq!(d.value, c.value, "{:?}", d.metric);
                assert_eq!(d.status, c.status);
                assert_eq!(d.provenance.plan_hash, c.provenance.plan_hash);
                assert_ne!(d.provenance.input_hash, c.provenance.input_hash);
            }
        }
        // Tensor and both reference terminal modes label the same batch identically.
        for (t, (r, f)) in tc
            .iter()
            .flatten()
            .zip(rc.iter().flatten().zip(fc.iter().flatten()))
        {
            assert_eq!(t.unit, r.unit);
            assert_eq!(t.unit, f.unit);
        }
        assert_eq!(tc[0][1].unit, "nmol/L*day");
    }

    fn sample_plan(metrics: Vec<MetricId>) -> ExecutionPlan {
        ExecutionPlan {
            metrics,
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
                exclude_tmax: false,
                require_positive_lambda: true,
                min_adjusted_r2: None,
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
                include_terminal_candidates: false,
                include_rejection_reasons: false,
            },
            exposure_strategy: opnca_policy::ExposureStrategy::default(),
        }
    }

    #[test]
    fn graph_plans_minimal_nodes_for_cmax_only() {
        let graph = MetricGraph::new();
        let plan = sample_plan(vec![MetricId::Cmax, MetricId::Tmax]);
        let schedule = graph.plan_execution(&plan).unwrap();

        assert!(schedule
            .required_nodes
            .contains(&OperatorNode::PreparedBatch));
        assert!(schedule.required_nodes.contains(&OperatorNode::Extrema));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Exposure));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Terminal));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Dose));
        assert!(!schedule.required_nodes.contains(&OperatorNode::SteadyState));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Urine));
        assert!(!schedule
            .required_nodes
            .contains(&OperatorNode::DoseNormalized));

        assert_eq!(
            schedule.execution_order,
            vec![OperatorNode::PreparedBatch, OperatorNode::Extrema]
        );
    }

    #[test]
    fn graph_plans_minimal_nodes_for_auc_last_only() {
        let graph = MetricGraph::new();
        let plan = sample_plan(vec![MetricId::AucLast]);
        let schedule = graph.plan_execution(&plan).unwrap();

        assert!(schedule
            .required_nodes
            .contains(&OperatorNode::PreparedBatch));
        assert!(schedule.required_nodes.contains(&OperatorNode::Exposure));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Extrema));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Terminal));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Dose));

        assert_eq!(
            schedule.execution_order,
            vec![OperatorNode::PreparedBatch, OperatorNode::Exposure]
        );
    }

    #[test]
    fn graph_plans_prerequisites_for_clearance() {
        let graph = MetricGraph::new();
        let plan = sample_plan(vec![MetricId::Cl]);
        let schedule = graph.plan_execution(&plan).unwrap();

        assert!(schedule
            .required_nodes
            .contains(&OperatorNode::PreparedBatch));
        assert!(schedule.required_nodes.contains(&OperatorNode::Exposure));
        assert!(schedule.required_nodes.contains(&OperatorNode::Terminal));
        assert!(schedule.required_nodes.contains(&OperatorNode::Dose));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Extrema));
        assert!(!schedule.required_nodes.contains(&OperatorNode::SteadyState));
        assert!(!schedule.required_nodes.contains(&OperatorNode::Urine));

        // Verify topological order: PreparedBatch < Exposure < Terminal < Dose
        let pos = |node: OperatorNode| {
            schedule
                .execution_order
                .iter()
                .position(|&n| n == node)
                .unwrap()
        };
        assert!(pos(OperatorNode::PreparedBatch) < pos(OperatorNode::Exposure));
        assert!(pos(OperatorNode::Exposure) < pos(OperatorNode::Terminal));
        assert!(pos(OperatorNode::Terminal) < pos(OperatorNode::Dose));
    }

    #[test]
    fn graph_produces_mermaid_and_dot() {
        let graph = MetricGraph::new();
        let mermaid = graph.to_mermaid(&[MetricId::Cmax, MetricId::Cl]);
        assert!(mermaid.contains("flowchart TD"));
        assert!(mermaid.contains("EXT"));
        assert!(mermaid.contains("DOSE"));

        let dot = graph.to_dot(&[MetricId::Cmax, MetricId::Cl]);
        assert!(dot.contains("digraph MetricGraph"));
        assert!(dot.contains("Extrema"));
    }

    #[test]
    fn graph_explains_plan() {
        let graph = MetricGraph::new();
        let plan = sample_plan(vec![MetricId::Cmax, MetricId::AucLast, MetricId::Cl]);
        let explanation = graph.explain(&plan).unwrap();

        assert_eq!(explanation.schedule.metrics.len(), 3);
        let dose_exp = explanation
            .node_explanations
            .iter()
            .find(|n| n.node == OperatorNode::Dose)
            .unwrap();
        assert!(dose_exp.is_required);
        assert!(dose_exp.required_by_metrics.contains(&MetricId::Cl));
    }

    #[test]
    fn tensor_engine_executes_plan_via_trait() {
        let backend = NdarrayBackend;
        let tensor_engine = TensorEngine::new(backend);
        let batch = sample_batch();
        let plan = sample_plan(vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::Cl,
        ]);

        let results = tensor_engine.execute(&batch, &plan).unwrap();
        assert_eq!(results.len(), 1);
        let row = &results[0];
        assert_eq!(row.len(), 5);

        let cmax = &row[0];
        assert_eq!(cmax.metric, MetricId::Cmax);
        assert_eq!(cmax.status, ResultStatus::Ok);
        assert_eq!(cmax.value, Some(10.0));
        assert!(cmax.provenance.plan_hash.is_some());

        let cl = &row[4];
        assert_eq!(cl.metric, MetricId::Cl);
        assert_eq!(cl.status, ResultStatus::Ok);
        assert!(cl.value.is_some());
    }

    #[test]
    fn reference_engine_executes_plan_via_trait() {
        let ref_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let batch = sample_batch();
        let plan = sample_plan(vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::Cl,
        ]);

        let results = ref_engine.execute(&batch, &plan).unwrap();
        assert_eq!(results.len(), 1);
        let row = &results[0];
        assert_eq!(row.len(), 5);

        let cmax = &row[0];
        assert_eq!(cmax.metric, MetricId::Cmax);
        assert_eq!(cmax.status, ResultStatus::Ok);
        assert_eq!(cmax.value, Some(10.0));
        assert!(cmax.provenance.plan_hash.is_some());

        let cl = &row[4];
        assert_eq!(cl.metric, MetricId::Cl);
        assert_eq!(cl.status, ResultStatus::Ok);
        assert!(cl.value.is_some());
    }

    #[test]
    fn tensor_and_reference_engines_agree_on_planned_execution() {
        let backend = NdarrayBackend;
        let tensor_engine = TensorEngine::new(backend);
        let ref_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let batch = sample_batch();
        let plan = sample_plan(vec![
            MetricId::Cmax,
            MetricId::Tmax,
            MetricId::AucLast,
            MetricId::LambdaZ,
            MetricId::HalfLife,
            MetricId::AucInfObs,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::Vss,
        ]);

        let tensor_results = tensor_engine.execute(&batch, &plan).unwrap();
        let ref_results = ref_engine.execute(&batch, &plan).unwrap();

        assert_eq!(tensor_results.len(), ref_results.len());
        for (t_row, r_row) in tensor_results.iter().zip(ref_results.iter()) {
            assert_eq!(t_row.len(), r_row.len());
            for (t_res, r_res) in t_row.iter().zip(r_row.iter()) {
                assert_eq!(t_res.metric, r_res.metric);
                assert_eq!(t_res.status, r_res.status);
                match (t_res.value, r_res.value) {
                    (Some(tv), Some(rv)) => {
                        assert!(
                            (tv - rv).abs() < 1e-6 || (tv - rv).abs() / tv.abs() < 1e-4,
                            "metric {:?}: tensor={} ref={}",
                            t_res.metric,
                            tv,
                            rv
                        );
                    }
                    (None, None) => {}
                    _ => panic!(
                        "mismatch for metric {:?}: tensor={:?} ref={:?}",
                        t_res.metric, t_res.value, r_res.value
                    ),
                }
            }
        }
    }
}
