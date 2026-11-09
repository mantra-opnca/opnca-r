//! Model-assisted pharmacokinetic profile reconstruction and differentiable workflows
//! used by `opnca-cli` and the R bindings: C-QTc, dose-proportionality, metabolite/
//! unbound PK, cohort morphometry, information geometry, and differentiable NCA.
//!
//! This crate has no optional features and no dependency on `burn`/`burn-flex`. The
//! Burn/Flex-based neural-reconstruction and tensor-backend research this crate used
//! to contain (empirical/mechanistic neural-ODE reconstructors, the attentive neural
//! process, and the Flex-vs-ndarray benchmark harness) now lives in the sibling
//! `opnca-ml-research` crate, which depends back on this one for shared types like
//! [`ProfileReconstructor`]. See that crate's README for why it's kept separate
//! (issues #18/#19: those experiments are documented negative results, not WIP).

pub mod clean_curve;
pub mod cqt;
pub mod data;
pub mod design;
pub mod differentiable;
pub mod dose_proportionality;
pub mod endpoints;
pub mod error;
pub mod evaluation;
pub mod geometry;
pub mod metabolite;
pub mod morphometry;
pub mod optimization;
pub mod readout;

pub mod reconstruction;
pub(crate) mod sim_rng;
pub mod simulation;
pub(crate) mod stats_shared;

pub use clean_curve::{
    reconstruct_clean_curves, CleanCurveConfig, CleanCurveOutput, CleanCurvePoint,
    CleanProfileCurve,
};
pub use cqt::{
    apply_rate_correction_batch, check_baseline_rate_correction,
    compute_placebo_corrected_delta_delta, correct_qt, estimate_individual_qtc_exponent,
    evaluate_assay_sensitivity, evaluate_cqt_at_cmax, evaluate_cqt_diagnostics,
    evaluate_delta_delta_cmax, evaluate_rate_correction_sensitivity, fit_cqt_joint_model,
    fit_cqt_model, predict_cqt, predict_delta_delta_qtc, screen_cqt_hysteresis, test_cqt_linearity,
    AssaySensitivityConfig, AssaySensitivityResult, BaselineCorrectionCheckResult,
    CqtDiagnosticsReport, CqtJointObservation, CqtModelConfig, CqtModelFit, CqtObservation,
    CqtPrediction, DeltaDeltaQtcPair, HysteresisTestResult, LinearityTestResult,
    PositiveControlObservation, RateCorrectionMethod, RateCorrectionSensitivityResult,
    RawQtObservation, SubjectBaseline, TimeCovariateMode, TimepointCi,
};
pub use design::{rank_sampling_times, SamplingRecommendation};
pub use differentiable::{
    end_to_end_auc_sensitivity, evaluate_soft_blq_gate, evaluate_soft_cmax, evaluate_soft_tmax,
    exposure_sensitivity, frozen_suffix_terminal_sensitivity, hybrid_auc_sensitivity,
    hybrid_aumc_sensitivity, linear_auc_sensitivity, linear_aumc_sensitivity,
    log_down_auc_sensitivity, one_compartment_sensitivities, ExposureSensitivity,
    OneCompParameters, SurrogateEvaluation, SurrogateMetric, TerminalSensitivity,
};
pub use dose_proportionality::{
    compile_dose_proportionality_csr_summary, evaluate_dose_curvature,
    evaluate_dose_proportionality, fit_power_model, test_power_model_lack_of_fit,
    DoseCohortSummary, DoseCurvatureReport, DoseObservation, DoseProportionalityCsrSummary,
    DoseProportionalityDecision, HummelCriteria, LackOfFitResult, LocalElasticitySegment,
    PowerModelFit, ProportionalityClassification, StandardErrorMethod,
};
pub use endpoints::{
    EndpointConditioningBatch, EndpointEvidenceSource, EndpointMetric, ENDPOINT_COUNT,
};
pub use error::MlError;
pub use evaluation::{
    evaluate_masked_folds, evaluate_synthetic_robustness, EndpointErrorSummary,
    MaskedEvaluationConfig, MaskedEvaluationReport, PointPredictionSummary, RobustnessGateConfig,
    SyntheticRobustnessReport,
};
pub use geometry::{
    alpha_geodesic_mean, alpha_geodesic_mean_derivatives, compute_natural_gradient,
    compute_symmetric_eigenvalues, default_candidate_pool, default_fim_calibration_scenarios,
    evaluate_alpha_auc_and_sensitivity, evaluate_bates_watts_curvature,
    evaluate_corpus_fim_analysis, evaluate_fim_diagnostics, evaluate_fisher_information_matrix,
    extract_nca_anchors, fit_model_natural_gradient, format_cohort_parameter_blocks,
    format_nlmixr2_block, format_parameter_block, identify_base_model, identify_cohort_base_model,
    invert_symmetric_metric, optimize_sampling_design_diffeomorphic,
    optimize_sampling_design_riemannian, provide_robust_initial_estimates, run_fim_calibration,
    Administration, AdministrationRoute, AlphaConnectionConfig, BaseModelIdentificationReport,
    BatesWattsDiagnostics, CandidateFitFailure, CohortBaseModelReport, CohortCandidateSupport,
    CohortParameterSummary, CorpusFimEvaluationReport, DispositionStructure, EhrStructure,
    EliminationStructure, FimCalibrationAssessment, FimCalibrationConfig, FimCalibrationReport,
    FimCalibrationScenario, FimDiagnostics, FimObservation, FimProfile, IdentifiabilityStatus,
    MacroConstants, MechanismSelectionSummary, ModelFitResult, ModelSearchConfig, ModelStructure,
    NcaAnchors, ObservationState, OralAbsorptionStructure, ParameterTransform, PkManifoldModel,
    PooledTransitScreening, PredosePolicy, ResidualErrorStructure, RobustInitialEstimateReport,
    SamplingDensity, SamplingSimplexManifold,
};
pub use metabolite::{
    compute_constant_unbound_exposure, compute_constant_unbound_exposure_with_uncertainty,
    compute_metabolite_ratios, compute_saturable_unbound_profile,
    diagnose_cohort_metabolite_kinetics, diagnose_metabolite_kinetics,
    evaluate_mist_disproportionate_metabolite, evaluate_mpr_sensitivity,
    evaluate_saturable_unbound_sensitivity, propagate_saturable_unbound_uncertainty,
    solve_langmuir_unbound_concentration, AucBasis, CohortKineticsReport, ConstantUnboundSummary,
    ConstantUnboundSummaryWithCi, FlipFlopDiagnostic, FuAssayMethod, FuMeasurement,
    LangmuirBindingParameters, MetaboliteRatioSummary, MistDisproportionateAssessment,
    MprSensitivity, ParentMetabolitePair, RateLimitingKinetics, SaturableUnboundProfile,
    SaturableUnboundSensitivity, SaturableUnboundUncertainty, DEFAULT_MIST_THRESHOLD_FRACTION,
};
pub use morphometry::{
    evaluate_feature_attribution, extract_morphological_features, find_optimal_warping,
    srvf_l2_distance, AbsorptionGeometry, CohortMorphometryConfig, CohortMorphometryReconstructor,
    CohortShapeDictionary, DiffeomorphicWarping, ElasticCurve, ExtremumFeature,
    FeatureAttributionReport, LogSlopeInflection, MorphologicalDiagnostics, PeakSamplePlacement,
    ProfileLatentCoordinates, ReboundHumpFeature, ShapeEigenmode, SrvfRepresentation,
};
pub use optimization::{
    analytic_auc_inf, analytic_tmax_cmax, evaluate_composite_design_loss_and_gradient,
    evaluate_design_loss_and_gradient, optimize_composite_sampling_design, optimize_dose_bisection,
    optimize_dose_gradient, optimize_sampling_design_finite_difference,
    optimize_sampling_design_gradient, propose_sampling_design, run_sampling_design_calibration,
    DesignOptimizationConfig, DesignOptimizationResult, DoseOptimizationConfig,
    DoseOptimizationResult, SamplingDesignCalibrationCell, SamplingDesignCalibrationConfig,
    SamplingDesignCalibrationReport, SamplingDesignProposal, SamplingObjectiveWeights,
    ScenarioDiagnostic,
};
pub use readout::{
    model_assisted_nca, MlMetricSummary, ModelAssistedNcaConfig, ModelAssistedNcaOutput,
};
pub use reconstruction::{
    CovariateBatch, DoseEvent, DrawLayout, EndpointConditioningProvenance,
    PointReliabilityDiagnostics, ProfileReconstructor, QueryGridPolicy, ReconstructionDiagnostics,
    ReconstructionProvenance, ReconstructionRequest, ReconstructionTile,
};
#[allow(deprecated)]
pub use simulation::run_tensor_resident_simulation_pipeline;
pub use simulation::{
    compute_batched_exposure, evaluate_batched_bioequivalence, run_inline_loop_pipeline,
    run_profile_wise_unrolled_pipeline, run_whole_batch_engine_pipeline,
    simulate_batched_population_pk, student_t_critical_value, BioequivalenceCriteria,
    BioequivalenceReport, PipelineTelemetry, SimulationBatch, SimulationConfig,
};
