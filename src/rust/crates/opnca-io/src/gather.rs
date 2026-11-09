//! The presentation-boundary "gather" step (spec §11.11, §6.1).
//! `gather_tensor` and `gather_reference` evaluate execution plans via
//! [`opnca_metric_graph`], computing only the required intermediate stages and
//! embedding the deterministic `plan_hash` in metric provenance.

use ndarray::Array2;
use opnca_backend_api::FusedNcaKernels;
use opnca_likelihood::{
    build_imputation_tile, fit_censored_terminal_candidates, fit_occasion_imputation_model,
    CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig,
};
use opnca_metric_graph::{
    compute_input_hash, execute_reference_plan, execute_tensor_plan, hash_from_components, unit_for,
};
use opnca_policy::{
    BlqPolicy, DiagnosticPolicy, ExecutionPlan, ExposureStrategy, IntegrationPolicy,
    IntervalPolicy, MemoryPolicy, MissingnessPolicy, NumericalPolicy, OutOfSupportPolicy,
    RoutePolicy, TerminalSelectionPolicy,
};
use opnca_reference_engine::ReferenceEngine;
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    BatchInput, Estimand, ImputationProvenance, MetricId, MetricProvenance, MetricResult,
    ModelProvenance, QualityFlag, ResultStatus, UnitSpecification,
};

use crate::error::GatherError;
use crate::input::{self, RawColumns};
use crate::metric_id;
/// Explicit request for a second, censored-lognormal terminal estimand. Conventional
/// observed-only rows are retained by default and model-assisted rows are appended,
/// never silently substituted in place.
#[derive(Debug, Clone, Copy)]
pub struct CensoredOutputPolicy {
    pub config: CensoredTerminalConfig,
    pub include_observed_only: bool,
}

#[derive(Debug, Clone)]
pub struct ImputationOutputPolicy {
    pub config: MultipleImputationConfig,
    pub include_observed_only: bool,
    pub impute_blq: bool,
}

const CENSORED_TERMINAL_METRICS: &[MetricId] = &[
    MetricId::LambdaZ,
    MetricId::HalfLife,
    MetricId::AucInfObs,
    MetricId::AucInfPred,
    MetricId::PctAucExtrapolated,
    MetricId::AumcInfObs,
    MetricId::AumcInfPred,
    MetricId::TerminalSpan,
    MetricId::NumberTerminalHalfLives,
];

fn censored_terminal_metric(metric: MetricId) -> bool {
    CENSORED_TERMINAL_METRICS.contains(&metric)
}

/// A profile whose every sampled cell is excluded has no data to analyse. Report it as
/// insufficient data with [`QualityFlag::NoQuantifiableObservation`] on every metric, never a
/// number, whatever its (placeholder) dose and route cells held. Applied once per batch to
/// both engines' output, so the two stay in agreement without sharing any computation.
fn mark_all_excluded_profiles(batch: &BatchInput, results: &mut [Vec<MetricResult>]) {
    for (i, profile) in results.iter_mut().enumerate() {
        if i >= batch.excluded.nrows() {
            break;
        }
        let mut sampled = 0usize;
        let mut excluded = 0usize;
        for t in 0..batch.excluded.ncols() {
            if !batch.structural[[i, t]] {
                sampled += 1;
                if batch.excluded[[i, t]] {
                    excluded += 1;
                }
            }
        }
        if sampled == 0 || excluded != sampled {
            continue;
        }
        for result in profile.iter_mut() {
            result.value = None;
            result.status = ResultStatus::InsufficientData;
            if !result
                .flags
                .contains(&QualityFlag::NoQuantifiableObservation)
            {
                result.flags.push(QualityFlag::NoQuantifiableObservation);
            }
        }
    }
}

fn check_supported(metrics: &[MetricId]) -> Result<(), GatherError> {
    for &m in metrics {
        if !metric_id::is_supported(m) {
            return Err(GatherError::UnsupportedMetric(m));
        }
    }
    Ok(())
}

/// Compute [`MetricResult`]s for every profile in `batch` using the tensor engine,
/// executing only the required operator stages planned by `opnca_metric_graph`.
/// Always uses the default fused exposure kernel; see
/// [`gather_tensor_with_strategy`] to select an alternate strategy.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    gather_tensor_with_strategy(
        engine,
        batch,
        metrics,
        integration,
        terminal,
        route,
        blq,
        missingness,
        ExposureStrategy::Fused,
    )
}

/// Same as [`gather_tensor`], with an explicit exposure-computation strategy
/// (issue #12 follow-up: wires APSO into the real `calculate` gather path as
/// a selectable, non-default alternative — see `--exposure-engine`).
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_with_strategy<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    exposure_strategy: ExposureStrategy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let plan = ExecutionPlan {
        metrics: metrics.to_vec(),
        integration: *integration,
        terminal: *terminal,
        missingness,
        blq: *blq,
        interval: IntervalPolicy {
            out_of_support: OutOfSupportPolicy::Reject,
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
        exposure_strategy,
    };
    let mut results = execute_tensor_plan(engine, batch, &plan).map_err(GatherError::from)?;
    mark_all_excluded_profiles(batch, &mut results);
    Ok(results)
}

fn criterion_token(criterion: LikelihoodCriterion) -> &'static str {
    match criterion {
        LikelihoodCriterion::Aic => "aic",
        LikelihoodCriterion::Aicc => "aicc",
        LikelihoodCriterion::Bic => "bic",
    }
}

fn finite_option(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}

/// Append explicitly labeled censored-lognormal terminal estimates to the ordinary
/// tensor-engine result surface. The likelihood fit consumes the original orthogonal
/// BLQ mask; the observed-only exposure basis is computed through the conventional
/// policy path and is never overwritten.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_censored<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    censored: &CensoredOutputPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    check_supported(metrics)?;
    if !metrics.iter().copied().any(censored_terminal_metric) {
        return Err(GatherError::InvalidModelAssistedRequest(
            "censored-lognormal mode requires at least one terminal metric (lambda_z, half_life, aucinf_*, aumcinf_*, pct_auc_extrapolated, terminal_span, or n_terminal_half_lives)"
                .into(),
        ));
    }
    if batch.lloq.is_none() {
        return Err(GatherError::InvalidModelAssistedRequest(
            "censored-lognormal mode requires an LLOQ column".into(),
        ));
    }

    let mut out = gather_tensor(
        engine,
        batch,
        metrics,
        integration,
        terminal,
        route,
        blq,
        missingness,
    )?;
    if !censored.include_observed_only {
        for row in &mut out {
            row.retain(|result| !censored_terminal_metric(result.metric));
        }
    }

    let fit = fit_censored_terminal_candidates(batch, &censored.config)
        .map_err(|error| GatherError::Backend(error.to_string()))?;
    let input_hash = compute_input_hash(batch);
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let mut effective_integration = *integration;
    effective_integration.bridge_missing = missingness == MissingnessPolicy::ExcludeAndBridge;
    let exposure = engine
        .compute_exposure_metrics(&prepared.batch, &effective_integration)
        .map_err(|error| GatherError::Backend(error.to_string()))?;
    let auc_last = exposure.auc_last_for(effective_integration.method);
    let aumc_last = exposure.aumc_last_for(effective_integration.method);

    for profile in 0..batch.concentration.dim().0 {
        let selected = fit.selected_slot[[profile, 0]];
        let first_candidate = (0..censored.config.shortlist_size)
            .find(|&slot| fit.prescreen.start_index[[profile, slot]] >= 0);
        let diagnostic_slot = (selected >= 0)
            .then_some(selected as usize)
            .or(first_candidate);

        let mut flags = vec![
            QualityFlag::ModelAssistedEstimate,
            QualityFlag::BlqCensoredLikelihood,
        ];
        let any_candidate = first_candidate.is_some();
        let any_separation = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.separation[[profile, slot]]);
        let any_boundary = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.boundary_limited[[profile, slot]]);
        let any_insufficient = (0..censored.config.shortlist_size).any(|slot| {
            fit.prescreen.start_index[[profile, slot]] >= 0
                && fit.diagnostics.insufficient_quantifiable_information[[profile, slot]]
        });
        let any_converged = (0..censored.config.shortlist_size)
            .any(|slot| fit.diagnostics.converged[[profile, slot]]);
        if any_separation {
            flags.push(QualityFlag::LikelihoodSeparation);
        }
        if any_boundary {
            flags.push(QualityFlag::LikelihoodBoundaryLimited);
        }
        if any_insufficient || !any_candidate {
            flags.push(QualityFlag::InsufficientQuantifiableInformation);
        }
        if !any_candidate {
            flags.push(QualityFlag::TerminalInsufficientPoints);
        } else if !any_converged || selected < 0 {
            flags.push(QualityFlag::TerminalNonConverged);
        }

        let status = if selected >= 0 {
            ResultStatus::Ok
        } else if !any_candidate || any_insufficient {
            ResultStatus::NotIdentifiable
        } else {
            ResultStatus::Failed
        };

        let model = if let Some(slot) = diagnostic_slot {
            ModelProvenance {
                model: "terminal-lognormal-tobit".into(),
                censoring_assumption:
                    "independent left-censored normal residuals on log concentration at the reported per-cell LLOQ"
                        .into(),
                selection_criterion: criterion_token(censored.config.criterion).into(),
                selected_start_index: (selected >= 0)
                    .then_some(fit.prescreen.start_index[[profile, slot]] as usize),
                observed_cells: fit.observed_count[[profile, slot]],
                censored_cells: fit.blq_count[[profile, slot]],
                converged: fit.diagnostics.converged[[profile, slot]],
                iterations: fit.diagnostics.iterations[[profile, slot]],
                projected_gradient_norm: finite_option(
                    fit.diagnostics.projected_gradient_norm[[profile, slot]],
                ),
                boundary_limited: fit.diagnostics.boundary_limited[[profile, slot]],
                separation: fit.diagnostics.separation[[profile, slot]],
                insufficient_quantifiable_information: fit
                    .diagnostics
                    .insufficient_quantifiable_information[[profile, slot]],
                sigma: finite_option(fit.sigma[[profile, slot]]),
                log_likelihood: finite_option(fit.log_likelihood[[profile, slot]]),
                criterion_value: finite_option(fit.criterion_value[[profile, slot]]),
            }
        } else {
            ModelProvenance {
                model: "terminal-lognormal-tobit".into(),
                censoring_assumption:
                    "independent left-censored normal residuals on log concentration at the reported per-cell LLOQ"
                        .into(),
                selection_criterion: criterion_token(censored.config.criterion).into(),
                selected_start_index: None,
                observed_cells: 0,
                censored_cells: 0,
                converged: false,
                iterations: 0,
                projected_gradient_norm: None,
                boundary_limited: any_boundary,
                separation: any_separation,
                insufficient_quantifiable_information: true,
                sigma: None,
                log_likelihood: None,
                criterion_value: None,
            }
        };

        let selected_values = if selected >= 0 {
            let slot = selected as usize;
            let slope = fit.slope[[profile, slot]];
            let lambda = -slope;
            let half_life = std::f64::consts::LN_2 / lambda;
            let start_index = fit.selected_start_index[[profile, 0]] as usize;
            let start_time = batch.actual_time[[profile, start_index]];
            let tlast = exposure.tlast[[profile, 0]];
            let terminal_span = tlast - start_time;
            let n_half_lives = terminal_span / half_life;
            let observed_clast = exposure.clast[[profile, 0]];
            let predicted_clast = (fit.intercept[[profile, slot]] + slope * tlast).exp();
            let auc_obs = auc_last[[profile, 0]] + observed_clast / lambda;
            let auc_pred = auc_last[[profile, 0]] + predicted_clast / lambda;
            let aumc_obs = aumc_last[[profile, 0]]
                + tlast * observed_clast / lambda
                + observed_clast / (lambda * lambda);
            let aumc_pred = aumc_last[[profile, 0]]
                + tlast * predicted_clast / lambda
                + predicted_clast / (lambda * lambda);
            let pct = 100.0 * (auc_obs - auc_last[[profile, 0]]) / auc_obs;
            Some([
                lambda,
                half_life,
                auc_obs,
                auc_pred,
                pct,
                aumc_obs,
                aumc_pred,
                terminal_span,
                n_half_lives,
            ])
        } else {
            None
        };

        for &metric in metrics
            .iter()
            .filter(|&&metric| censored_terminal_metric(metric))
        {
            let metric_index = CENSORED_TERMINAL_METRICS
                .iter()
                .position(|&candidate| candidate == metric)
                .expect("metric was filtered through the censored terminal list");
            let value = selected_values
                .as_ref()
                .and_then(|values| finite_option(values[metric_index]));
            out[profile].push(MetricResult {
                metric,
                estimand: Estimand::ModelAssisted,
                value,
                unit: unit_for(metric, &prepared.batch),
                status,
                flags: flags.clone(),
                provenance: MetricProvenance {
                    engine: "tensor:censored-lognormal".into(),
                    backend: "ndarray-cpu".into(),
                    plan_hash: Some(hash_from_components(
                        metrics,
                        integration,
                        terminal,
                        route,
                        blq,
                        missingness,
                    )),
                    input_hash: Some(input_hash.clone()),
                    observations: Some(prepared.provenance[profile].clone()),
                    model: Some(model.clone()),
                    imputation: None,
                },
            });
        }
    }

    Ok(out)
}

#[derive(Debug, Clone)]
struct PoolingState {
    count: usize,
    mean: f64,
    m2: f64,
    unit: String,
    status: ResultStatus,
    flags: Vec<QualityFlag>,
}

impl PoolingState {
    fn new() -> Self {
        Self {
            count: 0,
            mean: 0.0,
            m2: 0.0,
            unit: String::new(),
            status: ResultStatus::InsufficientData,
            flags: Vec::new(),
        }
    }

    fn update(&mut self, result: &MetricResult) {
        if self.unit.is_empty() {
            self.unit = result.unit.clone();
            self.status = result.status;
        }
        for &flag in &result.flags {
            if !self.flags.contains(&flag) {
                self.flags.push(flag);
            }
        }
        if let Some(value) = result.value.filter(|value| value.is_finite()) {
            self.count += 1;
            let delta = value - self.mean;
            self.mean += delta / self.count as f64;
            self.m2 += delta * (value - self.mean);
        }
    }
}

/// Run occasion-lognormal multiple imputation as tiled retained replicate and MNAR
/// sensitivity axes, then pool each scalar metric online. The production NCA engine is
/// invoked once per replicate tile on the entire expanded batch; it is never
/// dispatched profile by profile. Since current NCA metrics have no valid
/// complete-data variance `U_r`, only between-imputation dispersion is reported and
/// `total_variance` remains explicitly absent.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_imputed<B>(
    engine: &TensorEngine<B>,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    imputation: &ImputationOutputPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let config = &imputation.config;
    let include_observed_only = imputation.include_observed_only;
    let impute_blq = imputation.impute_blq;
    check_supported(metrics)?;
    config
        .validate()
        .map_err(|error| GatherError::InvalidModelAssistedRequest(error.to_string()))?;
    let input_hash = compute_input_hash(batch);
    let prepared = engine
        .apply_conventional_policies(batch, blq, missingness)
        .map_err(GatherError::Backend)?;
    let model_batch = if impute_blq { batch } else { &prepared.batch };
    let model = fit_occasion_imputation_model(model_batch, config)
        .map_err(|error| GatherError::InvalidModelAssistedRequest(error.to_string()))?;

    let n_profiles = batch.concentration.dim().0;
    let n_sensitivity = config.sensitivity_shifts.len();
    let n_metrics = metrics.len();
    let mut pools = vec![vec![vec![PoolingState::new(); n_metrics]; n_profiles]; n_sensitivity];

    for replicate_start in (0..config.replicates).step_by(config.replicate_tile_size) {
        let replicate_end = (replicate_start + config.replicate_tile_size).min(config.replicates);
        let tile =
            build_imputation_tile(model_batch, &model, config, replicate_start..replicate_end)
                .map_err(|error| GatherError::Backend(error.to_string()))?;
        let completed = gather_tensor(
            engine,
            &tile.batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            MissingnessPolicy::ExcludeNoBridge,
        )?;
        for (sensitivity, sensitivity_pools) in pools.iter_mut().enumerate() {
            for local_replicate in 0..tile.replicate_count {
                for (profile, profile_pools) in sensitivity_pools.iter_mut().enumerate() {
                    let lane = tile.lane(profile, sensitivity, local_replicate);
                    for (metric_index, result) in completed[lane].iter().enumerate() {
                        profile_pools[metric_index].update(result);
                    }
                }
            }
        }
    }

    let mut out = if include_observed_only {
        gather_tensor(
            engine,
            batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
        )?
    } else {
        vec![Vec::new(); n_profiles]
    };

    let fitted_occasions = model
        .required_occasion
        .iter()
        .filter(|&&value| value)
        .count();
    let optimizer_boundary_limited = model
        .required_occasion
        .iter()
        .enumerate()
        .any(|(time, &required)| required && model.fit.diagnostics.boundary_limited[[0, time]]);
    let optimizer_separation = model
        .required_occasion
        .iter()
        .enumerate()
        .any(|(time, &required)| required && model.fit.diagnostics.separation[[0, time]]);
    let optimizer_converged = model
        .required_occasion
        .iter()
        .enumerate()
        .all(|(time, &required)| !required || model.fit.diagnostics.converged[[0, time]]);

    for (sensitivity, sensitivity_pools) in pools.iter().enumerate() {
        for (profile, profile_pools) in sensitivity_pools.iter().enumerate() {
            let imputed_missing_cells = (0..batch.concentration.dim().1)
                .filter(|&time| {
                    model_batch.missing[[profile, time]]
                        && !model_batch.structural[[profile, time]]
                        && !model_batch.excluded[[profile, time]]
                })
                .count();
            let imputed_blq_cells = (0..batch.concentration.dim().1)
                .filter(|&time| {
                    model_batch.blq[[profile, time]]
                        && !model_batch.structural[[profile, time]]
                        && !model_batch.missing[[profile, time]]
                        && !model_batch.excluded[[profile, time]]
                })
                .count();
            for (metric_index, &metric) in metrics.iter().enumerate() {
                let pool = &profile_pools[metric_index];
                let variance = (pool.count >= 2).then(|| pool.m2 / (pool.count - 1) as f64);
                let mut flags = pool.flags.clone();
                flags.retain(|flag| {
                    !matches!(
                        flag,
                        QualityFlag::BlqSubstituted
                            | QualityFlag::MissingSegmentBridged
                            | QualityFlag::MissingSegmentNotBridged
                    )
                });
                flags.push(QualityFlag::MultipleImputationEstimate);
                if pool.count < config.replicates {
                    flags.push(QualityFlag::PartialImputationReplicates);
                }
                if optimizer_boundary_limited {
                    flags.push(QualityFlag::LikelihoodBoundaryLimited);
                }
                if optimizer_separation {
                    flags.push(QualityFlag::LikelihoodSeparation);
                }
                let (value, status) = if pool.count >= 2 {
                    (Some(pool.mean), ResultStatus::Ok)
                } else if pool.count == 1 {
                    (Some(pool.mean), ResultStatus::InsufficientData)
                } else {
                    (None, pool.status)
                };
                out[profile].push(MetricResult {
                    metric,
                    estimand: Estimand::MultipleImputation,
                    value,
                    unit: pool.unit.clone(),
                    status,
                    flags,
                    provenance: MetricProvenance {
                        engine: "tensor:multiple-imputation".into(),
                        backend: "ndarray-cpu".into(),
                        plan_hash: Some(hash_from_components(
                            metrics,
                            integration,
                            terminal,
                            route,
                            blq,
                            missingness,
                        )),
                        input_hash: Some(input_hash.clone()),
                        observations: Some(prepared.provenance[profile].clone()),
                        model: None,
                        imputation: Some(ImputationProvenance {
                            model: "occasion-lognormal".into(),
                            missingness_assumption: "MAR conditional on common nominal occasion at shift 0; declared log-scale delta adjustment for MNAR sensitivity scenarios".into(),
                            censoring_assumption: if impute_blq {
                                "independent upper-truncated normal draws on log concentration below the reported per-cell LLOQ".into()
                            } else {
                                "BLQ cells follow the configured conventional policy and are not multiply imputed".into()
                            },
                            seed: config.seed,
                            replicates_requested: config.replicates,
                            replicates_used: pool.count,
                            replicate_tile_size: config.replicate_tile_size,
                            sensitivity_shift_log: config.sensitivity_shifts[sensitivity],
                            sensitivity_index: sensitivity,
                            imputed_missing_cells,
                            imputed_blq_cells,
                            fitted_occasions,
                            optimizer_converged,
                            optimizer_boundary_limited,
                            optimizer_separation,
                            between_imputation_variance: variance,
                            between_imputation_sd: variance.map(f64::sqrt),
                            within_imputation_variance: None,
                            total_variance: None,
                            uncertainty_kind: "between-imputation dispersion only; no valid complete-data within-imputation variance is available, so this is not a full Rubin inferential variance".into(),
                        }),
                    },
                });
            }
        }
    }
    Ok(out)
}

/// Compute [`MetricResult`]s for every profile in `batch` using the reference engine,
/// executing only the required operator stages planned by `opnca_metric_graph`.
#[allow(clippy::too_many_arguments)]
pub fn gather_reference(
    engine: &ReferenceEngine,
    batch: &BatchInput,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    engine_label: &str,
) -> Result<Vec<Vec<MetricResult>>, GatherError> {
    let plan = ExecutionPlan {
        metrics: metrics.to_vec(),
        integration: *integration,
        terminal: *terminal,
        missingness,
        blq: *blq,
        interval: IntervalPolicy {
            out_of_support: OutOfSupportPolicy::Reject,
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
        // Never read by `execute_reference_plan` — the reference engine has
        // its own independently implemented exposure computation and must
        // never be steered by this field (reference/tensor independence).
        exposure_strategy: ExposureStrategy::default(),
    };
    let mut results =
        execute_reference_plan(engine, batch, &plan, engine_label).map_err(GatherError::from)?;
    mark_all_excluded_profiles(batch, &mut results);
    Ok(results)
}

/// Compute [`MetricResult`]s for raw columns across one or more chunks using the tensor engine,
/// respecting the provided [`MemoryPolicy`]. `units` are the caller-declared display labels
/// every chunk is batched with (see [`input::batch_from_columns_with_units`]); the chunked
/// functions below all take them the same way. Always uses the default fused
/// exposure kernel; see [`gather_tensor_chunked_with_strategy`] to select an
/// alternate strategy.
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_chunked<B>(
    engine: &TensorEngine<B>,
    cols: &RawColumns,
    units: &UnitSpecification,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    memory: &MemoryPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    gather_tensor_chunked_with_strategy(
        engine,
        cols,
        units,
        metrics,
        integration,
        terminal,
        route,
        blq,
        missingness,
        memory,
        ExposureStrategy::Fused,
    )
}

/// Same as [`gather_tensor_chunked`], with an explicit exposure-computation
/// strategy (see [`gather_tensor_with_strategy`]).
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_chunked_with_strategy<B>(
    engine: &TensorEngine<B>,
    cols: &RawColumns,
    units: &UnitSpecification,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    memory: &MemoryPolicy,
    exposure_strategy: ExposureStrategy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let (n_profiles, max_t) = input::profile_summary(cols);
    let chunk_size = memory.compute_chunk_size(n_profiles, max_t);

    if chunk_size >= n_profiles {
        let batch = input::batch_from_columns_with_units(cols, units).map_err(GatherError::from)?;
        return gather_tensor_with_strategy(
            engine,
            &batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            exposure_strategy,
        );
    }

    let mut all_results = Vec::with_capacity(n_profiles);
    input::for_each_raw_chunk::<GatherError, _>(cols, chunk_size, |chunk| {
        let chunk_batch = input::batch_from_columns_with_units(chunk, units)?;
        let chunk_results = gather_tensor_with_strategy(
            engine,
            &chunk_batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            exposure_strategy,
        )?;
        all_results.extend(chunk_results);
        Ok(())
    })?;
    Ok(all_results)
}

/// Compute [`MetricResult`]s with censored terminal likelihood across one or more chunks using the tensor engine,
/// respecting the provided [`MemoryPolicy`].
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_censored_chunked<B>(
    engine: &TensorEngine<B>,
    cols: &RawColumns,
    units: &UnitSpecification,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    censored: &CensoredOutputPolicy,
    memory: &MemoryPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let (n_profiles, max_t) = input::profile_summary(cols);
    let chunk_size = memory.compute_chunk_size(n_profiles, max_t);

    if chunk_size >= n_profiles {
        let batch = input::batch_from_columns_with_units(cols, units).map_err(GatherError::from)?;
        return gather_tensor_censored(
            engine,
            &batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            censored,
        );
    }

    let mut all_results = Vec::with_capacity(n_profiles);
    input::for_each_raw_chunk::<GatherError, _>(cols, chunk_size, |chunk| {
        let chunk_batch = input::batch_from_columns_with_units(chunk, units)?;
        let chunk_results = gather_tensor_censored(
            engine,
            &chunk_batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            censored,
        )?;
        all_results.extend(chunk_results);
        Ok(())
    })?;
    Ok(all_results)
}

/// Compute [`MetricResult`]s with multiple imputation across one or more chunks using the tensor engine,
/// respecting the provided [`MemoryPolicy`].
#[allow(clippy::too_many_arguments)]
pub fn gather_tensor_imputed_chunked<B>(
    engine: &TensorEngine<B>,
    cols: &RawColumns,
    units: &UnitSpecification,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    imputation: &ImputationOutputPolicy,
    memory: &MemoryPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError>
where
    B: FusedNcaKernels<
        FloatTensor = Array2<f64>,
        BoolTensor = Array2<bool>,
        IndexTensor = Array2<i64>,
    >,
    B::Error: std::fmt::Display,
{
    let (n_profiles, max_t) = input::profile_summary(cols);
    let chunk_size = memory.compute_chunk_size(n_profiles, max_t);

    if chunk_size >= n_profiles {
        let batch = input::batch_from_columns_with_units(cols, units).map_err(GatherError::from)?;
        return gather_tensor_imputed(
            engine,
            &batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            imputation,
        );
    }

    let mut all_results = Vec::with_capacity(n_profiles);
    input::for_each_raw_chunk::<GatherError, _>(cols, chunk_size, |chunk| {
        let chunk_batch = input::batch_from_columns_with_units(chunk, units)?;
        let chunk_results = gather_tensor_imputed(
            engine,
            &chunk_batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            imputation,
        )?;
        all_results.extend(chunk_results);
        Ok(())
    })?;
    Ok(all_results)
}

/// Compute [`MetricResult`]s for raw columns across one or more chunks using the reference engine,
/// respecting the provided [`MemoryPolicy`].
#[allow(clippy::too_many_arguments)]
pub fn gather_reference_chunked(
    engine: &ReferenceEngine,
    cols: &RawColumns,
    units: &UnitSpecification,
    metrics: &[MetricId],
    integration: &IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    engine_label: &str,
    memory: &MemoryPolicy,
) -> Result<Vec<Vec<MetricResult>>, GatherError> {
    let (n_profiles, max_t) = input::profile_summary(cols);
    let chunk_size = memory.compute_chunk_size(n_profiles, max_t);

    if chunk_size >= n_profiles {
        let batch = input::batch_from_columns_with_units(cols, units).map_err(GatherError::from)?;
        return gather_reference(
            engine,
            &batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            engine_label,
        );
    }

    let mut all_results = Vec::with_capacity(n_profiles);
    input::for_each_raw_chunk::<GatherError, _>(cols, chunk_size, |chunk| {
        let chunk_batch = input::batch_from_columns_with_units(chunk, units)?;
        let chunk_results = gather_reference(
            engine,
            &chunk_batch,
            metrics,
            integration,
            terminal,
            route,
            blq,
            missingness,
            engine_label,
        )?;
        all_results.extend(chunk_results);
        Ok(())
    })?;
    Ok(all_results)
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_backend_ndarray::NdarrayBackend;
    use opnca_policy::{
        BlqSubstitution, CompatibilityMode, IntegrationMethod as IM, TerminalEstimator,
    };
    use opnca_reference_engine::ReferenceTerminalMode;

    fn integration() -> IntegrationPolicy {
        IntegrationPolicy {
            method: IM::LogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        }
    }

    fn terminal() -> TerminalSelectionPolicy {
        TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: false,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: TerminalEstimator::Ols,
            compatibility: CompatibilityMode::Pknca,
        }
    }

    fn route() -> RoutePolicy {
        RoutePolicy {
            require_identifiable_systemic_volume: true,
        }
    }

    fn blq() -> BlqPolicy {
        BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::Exclude,
            terminal: BlqSubstitution::Exclude,
        }
    }

    fn monoexponential_batch() -> BatchInput {
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids: vec!["S1".into(); 6],
            actual_time: (0..6).map(|i| i as f64).collect(),
            nominal_time: None,
            concentration: (0..6).map(|i| 80.0 * (-0.2 * i as f64).exp()).collect(),
            dose: vec![500.0; 6],
            route: vec!["iv-bolus".into(); 6],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
            interval: None,
        })
        .unwrap()
    }

    fn censored_terminal_batch() -> BatchInput {
        let noise = [
            0.03, -0.04, 0.02, -0.01, 0.04, -0.03, 0.01, -0.02, 0.03, 0.0,
        ];
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids: vec!["S1".into(); 10],
            actual_time: (0..10).map(|time| time as f64).collect(),
            nominal_time: None,
            concentration: (0..10)
                .map(|time| {
                    if time < 8 {
                        (3.0 - 0.32 * time as f64 + noise[time]).exp()
                    } else {
                        0.0
                    }
                })
                .collect(),
            dose: vec![100.0; 10],
            route: vec!["extravascular".into(); 10],
            infusion_duration: None,
            lloq: Some(vec![1.7; 10]),
            blq: Some((0..10).map(|time| time >= 8).collect()),
            missing: None,
            excluded: None,
            interval: None,
        })
        .unwrap()
    }

    fn imputation_batch() -> BatchInput {
        let mut ids = Vec::new();
        let mut actual_time = Vec::new();
        let mut nominal_time = Vec::new();
        let mut concentration = Vec::new();
        let mut missing = Vec::new();
        for profile in 0..4 {
            for time in 0..5 {
                ids.push(format!("S{}", profile + 1));
                actual_time.push(time as f64 + 0.01 * profile as f64);
                nominal_time.push(time as f64);
                let is_missing = profile == 0 && time == 2;
                concentration.push(if is_missing {
                    0.0
                } else {
                    (3.0 - 0.25 * time as f64 + 0.03 * profile as f64).exp()
                });
                missing.push(is_missing);
            }
        }
        crate::input::batch_from_columns(&crate::input::RawColumns {
            ids,
            actual_time,
            nominal_time: Some(nominal_time),
            concentration,
            dose: vec![100.0; 20],
            route: vec!["extravascular".into(); 20],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: Some(missing),
            excluded: None,
            interval: None,
        })
        .unwrap()
    }

    fn adam_like_cols(with_excluded_rows: bool) -> crate::input::RawColumns {
        // S1: IV bolus, optionally with an excluded predose row whose dose/route are blank.
        // S2: fully excluded, no dose, no route.
        let mut ids: Vec<String> = Vec::new();
        let mut time: Vec<f64> = Vec::new();
        let mut conc: Vec<f64> = Vec::new();
        let mut dose: Vec<f64> = Vec::new();
        let mut route: Vec<String> = Vec::new();
        let mut excluded: Vec<bool> = Vec::new();
        if with_excluded_rows {
            ids.push("S1".into());
            time.push(-0.25);
            conc.push(0.0);
            dose.push(f64::NAN);
            route.push("".into());
            excluded.push(true);
        }
        for i in 0..6 {
            ids.push("S1".into());
            time.push(i as f64);
            conc.push(80.0 * (-0.2 * i as f64).exp());
            dose.push(500.0);
            route.push("iv-bolus".into());
            excluded.push(false);
        }
        if with_excluded_rows {
            for t in [0.0, 1.0, 2.0] {
                ids.push("S2".into());
                time.push(t);
                conc.push(0.0);
                dose.push(f64::NAN);
                route.push("".into());
                excluded.push(true);
            }
        }
        crate::input::RawColumns {
            ids,
            actual_time: time,
            nominal_time: None,
            concentration: conc,
            dose,
            route,
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: Some(excluded),
            interval: None,
        }
    }

    #[test]
    fn excluded_rows_neither_block_nor_change_a_retained_profile_in_either_engine() {
        let metrics = [
            MetricId::Cmax,
            MetricId::AucLast,
            MetricId::Cl,
            MetricId::Vz,
            MetricId::HalfLife,
        ];
        let with = crate::input::batch_from_columns(&adam_like_cols(true)).unwrap();
        let without = crate::input::batch_from_columns(&adam_like_cols(false)).unwrap();

        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let run_tensor = |batch: &BatchInput| {
            gather_tensor(
                &tensor_engine,
                batch,
                &metrics,
                &integration(),
                &terminal(),
                &route(),
                &blq(),
                MissingnessPolicy::ExcludeAndBridge,
            )
            .unwrap()
        };
        let reference_engine =
            ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let run_reference = |batch: &BatchInput| {
            gather_reference(
                &reference_engine,
                batch,
                &metrics,
                &integration(),
                &terminal(),
                &route(),
                &blq(),
                MissingnessPolicy::ExcludeAndBridge,
                "reference:rolling",
            )
            .unwrap()
        };

        for (with_out, without_out) in [
            (run_tensor(&with), run_tensor(&without)),
            (run_reference(&with), run_reference(&without)),
        ] {
            assert_eq!(with_out.len(), 2);
            // S1 equals the same profile with the excluded row physically removed.
            for (a, b) in with_out[0].iter().zip(without_out[0].iter()) {
                assert_eq!(a.status, ResultStatus::Ok, "{:?}", a.metric);
                let (av, bv) = (a.value.unwrap(), b.value.unwrap());
                assert!(
                    (av - bv).abs() <= 1e-9 * av.abs().max(1.0),
                    "{:?}: {av} vs {bv}",
                    a.metric
                );
            }
            // S2 is reported, never computed.
            for result in &with_out[1] {
                assert_eq!(result.status, ResultStatus::InsufficientData);
                assert!(result.value.is_none());
                assert!(result
                    .flags
                    .contains(&QualityFlag::NoQuantifiableObservation));
            }
        }
    }

    #[test]
    fn tensor_and_reference_agree_on_cl_vz_half_life() {
        let batch = monoexponential_batch();
        let metrics = [
            MetricId::Cl,
            MetricId::Vz,
            MetricId::HalfLife,
            MetricId::LambdaZ,
        ];

        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let tensor_out = gather_tensor(
            &tensor_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap();

        let reference_engine =
            ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
        let reference_out = gather_reference(
            &reference_engine,
            &batch,
            &metrics,
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
            "reference:rolling",
        )
        .unwrap();

        assert_eq!(tensor_out.len(), 1);
        for (t, r) in tensor_out[0].iter().zip(reference_out[0].iter()) {
            assert_eq!(t.status, ResultStatus::Ok, "metric {:?}", t.metric);
            let (tv, rv) = (t.value.unwrap(), r.value.unwrap());
            assert!(
                (tv - rv).abs() <= 1e-6 * tv.abs().max(rv.abs()).max(1.0),
                "metric {:?}: tensor={tv} reference={rv}",
                t.metric
            );
        }

        let cl = tensor_out[0]
            .iter()
            .find(|r| r.metric == MetricId::Cl)
            .unwrap()
            .value
            .unwrap();
        // CL = dose * lambda_z / C0 = 500 * 0.2 / 80 = 1.25
        assert!((cl - 1.25).abs() < 1e-6);
    }

    #[test]
    fn unsupported_metrics_are_rejected() {
        let batch = monoexponential_batch();
        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let err = gather_tensor(
            &tensor_engine,
            &batch,
            &[MetricId::C0],
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
        )
        .unwrap_err();
        assert!(matches!(err, GatherError::UnsupportedMetric(MetricId::C0)));
    }

    #[test]
    fn censored_terminal_rows_are_distinct_and_fully_labeled() {
        let batch = censored_terminal_batch();
        let tensor_engine = TensorEngine::new(NdarrayBackend);
        let policy = CensoredOutputPolicy {
            config: CensoredTerminalConfig {
                shortlist_size: 3,
                tile_size: 2,
                min_observed: 3,
                exclude_tmax: true,
                ..CensoredTerminalConfig::default()
            },
            include_observed_only: true,
        };
        let out = gather_tensor_censored(
            &tensor_engine,
            &batch,
            &[MetricId::LambdaZ, MetricId::HalfLife],
            &integration(),
            &terminal(),
            &route(),
            &blq(),
            MissingnessPolicy::ExcludeAndBridge,
            &policy,
        )
        .unwrap();

        assert_eq!(out[0].len(), 4);
        let assisted: Vec<_> = out[0]
            .iter()
            .filter(|result| result.estimand == Estimand::ModelAssisted)
            .collect();
        assert_eq!(assisted.len(), 2);
        for result in assisted {
            assert_eq!(result.status, ResultStatus::Ok);
            assert!(result.value.is_some());
            assert!(result.flags.contains(&QualityFlag::ModelAssistedEstimate));
            assert!(result.flags.contains(&QualityFlag::BlqCensoredLikelihood));
            let model = result.provenance.model.as_ref().unwrap();
            assert!(model.converged);
            assert!(model.censored_cells > 0);
            assert_eq!(model.model, "terminal-lognormal-tobit");
        }
    }

    #[test]
    fn pooled_imputation_is_replicate_tile_invariant_and_explicitly_labeled() {
        let batch = imputation_batch();
        let engine = TensorEngine::new(NdarrayBackend);
        let base = MultipleImputationConfig {
            replicates: 8,
            seed: 42,
            replicate_tile_size: 1,
            sensitivity_shifts: vec![-0.25, 0.0, 0.25],
            ..MultipleImputationConfig::default()
        };
        let tiled = MultipleImputationConfig {
            replicate_tile_size: 5,
            ..base.clone()
        };
        let run = |config: &MultipleImputationConfig| {
            gather_tensor_imputed(
                &engine,
                &batch,
                &[MetricId::Cmax, MetricId::AucLast],
                &integration(),
                &terminal(),
                &route(),
                &blq(),
                MissingnessPolicy::ExcludeAndBridge,
                &ImputationOutputPolicy {
                    config: config.clone(),
                    include_observed_only: true,
                    impute_blq: false,
                },
            )
            .unwrap()
        };
        let one = run(&base);
        let five = run(&tiled);
        assert_eq!(one.len(), five.len());
        for profile in 0..one.len() {
            let first: Vec<_> = one[profile]
                .iter()
                .filter(|result| result.estimand == Estimand::MultipleImputation)
                .collect();
            let second: Vec<_> = five[profile]
                .iter()
                .filter(|result| result.estimand == Estimand::MultipleImputation)
                .collect();
            assert_eq!(first.len(), 6);
            for (left, right) in first.iter().zip(second.iter()) {
                assert_eq!(left.metric, right.metric);
                assert_eq!(left.value, right.value);
                assert_eq!(
                    left.provenance
                        .imputation
                        .as_ref()
                        .unwrap()
                        .between_imputation_variance,
                    right
                        .provenance
                        .imputation
                        .as_ref()
                        .unwrap()
                        .between_imputation_variance
                );
                assert!(left
                    .flags
                    .contains(&QualityFlag::MultipleImputationEstimate));
                let provenance = left.provenance.imputation.as_ref().unwrap();
                assert_eq!(provenance.replicates_used, 8);
                assert!(provenance.within_imputation_variance.is_none());
                assert!(provenance.total_variance.is_none());
            }
        }
    }
}
