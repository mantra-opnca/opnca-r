//! FIM diagnostics, compositional structural-model identification, robust
//! initial estimates, and cohort-level structural/IIV screening.

use ndarray::Array2;
use opnca_likelihood::{normal_inverse_mills_ratio, normal_log_cdf};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

use super::curvature::{evaluate_bates_watts_curvature, BatesWattsDiagnostics};
use super::natural_gradient::{
    compute_natural_gradient, evaluate_fisher_information_matrix, invert_symmetric_metric,
    Administration, AdministrationRoute, DispositionStructure, EhrStructure, EliminationStructure,
    ModelStructure, OralAbsorptionStructure, ParameterTransform, PkManifoldModel,
    ResidualErrorStructure,
};
use crate::data::synthetic::{DispositionModel, SyntheticCorpus};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimProfile {
    pub profile_id: String,
    pub times: Vec<f64>,
    pub concentrations: Vec<f64>,
    pub dose: f64,
    pub administration: Administration,
    /// Lower limit of quantification of this profile's assay. When set it replaces the
    /// search configuration's LLOQ for this profile only (lognormal error model); a
    /// concentration at or below it is left-censored. `None` keeps the configuration's own
    /// LLOQ (or its inference rule), so profiles built without it behave as before.
    #[serde(default)]
    pub lloq: Option<f64>,
}

/// State of one observation row, resolved by the caller from its own flags before a profile
/// is built. BLQ and missing are distinct: a BLQ row is a real assay result below the limit
/// (left-censored at the profile LLOQ), a missing row has no assay result and is dropped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ObservationState {
    Quantified,
    Blq,
    Missing,
    Excluded,
}

/// One row of a profile before eligibility is applied. `concentration` may be `None` for a
/// BLQ, missing or excluded row (a blank cell); a quantified row must carry one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FimObservation {
    pub time: f64,
    pub concentration: Option<f64>,
    pub state: ObservationState,
}

/// What to do with a retained observation at a negative time. The physical PK model starts
/// at the dose, so a predose observation cannot be fitted; a baseline/carryover model would
/// be a separate method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PredosePolicy {
    /// Leave predose rows out of the fit and count them. Never clamped to t = 0 and never
    /// treated as a postdose observation.
    #[default]
    Omit,
    /// Refuse a profile that has a retained predose row.
    Error,
}

/// Row accounting for one profile. `excluded`, `missing` and `predose` are rows left out of
/// the fit (disjoint, in that order of precedence); `blq` counts retained BLQ rows, which
/// stay in the fit as left-censored observations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FimAccounting {
    pub supplied: usize,
    pub retained: usize,
    pub excluded: usize,
    pub missing: usize,
    pub predose: usize,
    pub blq: usize,
}

impl FimProfile {
    /// Build a profile from observation rows: drop excluded and missing rows, apply the
    /// predose policy, sort by time, and report what was left out. No value is invented: a
    /// missing assay is dropped (never zero-filled), a BLQ row is kept as a censored
    /// observation at the profile LLOQ, and a BLQ row without an LLOQ is an error rather
    /// than a guess. The result is not validated; call [`FimProfile::validate`] to learn
    /// whether it is fit-eligible.
    pub fn from_observations(
        profile_id: &str,
        dose: f64,
        administration: Administration,
        lloq: Option<f64>,
        observations: &[FimObservation],
        predose: PredosePolicy,
    ) -> Result<(FimProfile, FimAccounting), MlError> {
        let mut accounting = FimAccounting {
            supplied: observations.len(),
            ..FimAccounting::default()
        };
        let mut kept: Vec<(f64, f64)> = Vec::new();
        for observation in observations {
            match observation.state {
                ObservationState::Excluded => {
                    accounting.excluded += 1;
                    continue;
                }
                ObservationState::Missing => {
                    accounting.missing += 1;
                    continue;
                }
                ObservationState::Quantified | ObservationState::Blq => {}
            }
            if observation.time.is_finite() && observation.time < 0.0 {
                if predose == PredosePolicy::Error {
                    return Err(MlError::InvalidRequest(format!(
                        "profile {profile_id:?} has a retained predose observation at time {}; \
                         the model starts at dosing (use predose = \"omit\" to leave it out)",
                        observation.time
                    )));
                }
                accounting.predose += 1;
                continue;
            }
            let value = match observation.state {
                ObservationState::Blq => {
                    if !lloq.is_some_and(|v| v.is_finite() && v > 0.0) {
                        return Err(MlError::InvalidRequest(format!(
                            "profile {profile_id:?} has a BLQ observation but no positive LLOQ; \
                             supply the LLOQ rather than letting one be assumed"
                        )));
                    }
                    accounting.blq += 1;
                    // Censored by the likelihood at the profile LLOQ; the stored value only
                    // has to sit at or below it.
                    0.0
                }
                _ => observation
                    .concentration
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| {
                        MlError::InvalidRequest(format!(
                        "profile {profile_id:?} has a quantified observation at time {} with no \
                         finite concentration (flag it BLQ, missing or excluded)",
                        observation.time
                    ))
                    })?,
            };
            kept.push((observation.time, value));
        }
        kept.sort_by(|a, b| a.0.total_cmp(&b.0));
        accounting.retained = kept.len();
        Ok((
            FimProfile {
                profile_id: profile_id.to_string(),
                times: kept.iter().map(|(t, _)| *t).collect(),
                concentrations: kept.iter().map(|(_, c)| *c).collect(),
                dose,
                administration,
                lloq,
            },
            accounting,
        ))
    }

    /// The residual-error model to fit this profile with: the configured one, with the
    /// profile's own LLOQ substituted for the lognormal model. Other error models have no
    /// censoring and are returned unchanged.
    pub fn residual_error(&self, configured: &ResidualErrorStructure) -> ResidualErrorStructure {
        match (configured, self.lloq) {
            (ResidualErrorStructure::LogNormal { sigma_log, .. }, Some(lloq)) => {
                ResidualErrorStructure::LogNormal {
                    sigma_log: *sigma_log,
                    lloq: Some(lloq),
                }
            }
            _ => configured.clone(),
        }
    }

    pub fn validate(&self) -> Result<(), MlError> {
        self.administration.validate()?;
        if self.profile_id.trim().is_empty() {
            return Err(MlError::InvalidRequest(
                "profile_id must not be empty".into(),
            ));
        }
        if self.times.len() != self.concentrations.len() || self.times.len() < 3 {
            return Err(MlError::InvalidRequest(
                "profile times and concentrations require matching lengths of at least three"
                    .into(),
            ));
        }
        if !self.dose.is_finite() || self.dose <= 0.0 {
            return Err(MlError::InvalidRequest(
                "dose must be positive and finite".into(),
            ));
        }
        if self
            .times
            .iter()
            .zip(&self.concentrations)
            .any(|(time, concentration)| {
                !time.is_finite()
                    || *time < 0.0
                    || !concentration.is_finite()
                    || *concentration < 0.0
            })
            || self.times.windows(2).any(|window| window[1] < window[0])
        {
            return Err(MlError::InvalidRequest(
                "times must be sorted/nonnegative and concentrations finite/nonnegative".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelSearchConfig {
    pub error_structure: ResidualErrorStructure,
    pub candidate_pool: Option<Vec<ModelStructure>>,
    pub max_iterations: usize,
    pub tolerance: f64,
    pub minimum_cohort_coverage: f64,
    pub alternative_delta_gic: f64,
    pub iiv_minimum_subjects: usize,
    pub iiv_heterogeneity_alpha: f64,
    pub iiv_minimum_i_squared_pct: f64,
    pub iiv_minimum_practical_variability_pct: f64,
}

impl Default for ModelSearchConfig {
    fn default() -> Self {
        Self {
            error_structure: ResidualErrorStructure::LogNormal {
                sigma_log: 0.10,
                lloq: None,
            },
            candidate_pool: None,
            max_iterations: 25,
            tolerance: 1e-4,
            minimum_cohort_coverage: 0.80,
            alternative_delta_gic: 2.0,
            iiv_minimum_subjects: 6,
            iiv_heterogeneity_alpha: 0.05,
            iiv_minimum_i_squared_pct: 25.0,
            iiv_minimum_practical_variability_pct: 10.0,
        }
    }
}

impl ModelSearchConfig {
    fn validate(&self) -> Result<(), MlError> {
        self.error_structure.validate()?;
        if self.max_iterations == 0
            || !self.tolerance.is_finite()
            || self.tolerance <= 0.0
            || !self.minimum_cohort_coverage.is_finite()
            || !(0.0..=1.0).contains(&self.minimum_cohort_coverage)
            || self.iiv_minimum_subjects < 2
            || !(0.0..1.0).contains(&self.iiv_heterogeneity_alpha)
            || !(0.0..=100.0).contains(&self.iiv_minimum_i_squared_pct)
            || self.iiv_minimum_practical_variability_pct < 0.0
        {
            return Err(MlError::InvalidRequest(
                "invalid model-search configuration".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum IdentifiabilityStatus {
    WellIdentified,
    WeaklyIdentified,
    Overparameterized,
    RankDeficient,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FimDiagnostics {
    pub parameter_dim: usize,
    pub parameter_names: Vec<String>,
    pub eigenvalues: Vec<f64>,
    pub condition_number: f64,
    pub log_det_fim: f64,
    pub trace_inv_fim: f64,
    pub standard_errors: Vec<f64>,
    pub relative_standard_errors_pct: Vec<f64>,
    pub correlation_matrix: Vec<Vec<f64>>,
    pub max_rse_pct: f64,
    pub identifiability_status: IdentifiabilityStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct NcaAnchors {
    pub cmax: f64,
    pub tmax: f64,
    pub auc_last: f64,
    pub lambda_z: f64,
    pub auc_inf: f64,
    pub cl_anchor: f64,
    pub vz_anchor: f64,
    pub ka_anchor: Option<f64>,
    pub two_comp_macro_constants: Option<MacroConstants>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MacroConstants {
    pub a_amplitude: f64,
    pub alpha_rate: f64,
    pub b_amplitude: f64,
    pub beta_rate: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ModelFitResult {
    pub structure: ModelStructure,
    pub model: PkManifoldModel,
    pub parameter_names: Vec<String>,
    pub parameter_estimates: Vec<f64>,
    pub sample_count: usize,
    /// Sum of standardized residual deviance contributions. Censored rows use
    /// `-2 log(Phi(z))`; this is not concentration-scale WRSS.
    pub objective_deviance: f64,
    pub residual_se: f64,
    pub observation_error: ResidualErrorStructure,
    pub resolved_lloq: Option<f64>,
    pub log_likelihood: f64,
    pub aic: f64,
    pub bic: f64,
    pub gic: f64,
    pub fim_diagnostics: FimDiagnostics,
    pub curvature_diagnostics: Option<BatesWattsDiagnostics>,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CandidateFitFailure {
    pub structure: ModelStructure,
    pub structurally_eligible: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BaseModelIdentificationReport {
    pub profile_id: String,
    pub administration: Administration,
    pub dose: f64,
    pub sample_count: usize,
    pub ranked_candidates: Vec<ModelFitResult>,
    pub candidate_failures: Vec<CandidateFitFailure>,
    pub recommended_structure: ModelStructure,
    pub recommended_fit: ModelFitResult,
    pub lrt_p_value: Option<f64>,
    pub selection_rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RobustInitialEstimateReport {
    pub target_structure: ModelStructure,
    pub nca_anchors: NcaAnchors,
    pub refined_fit: ModelFitResult,
    pub nonmem_theta_block: String,
    pub monolix_block: String,
    pub pumas_block: String,
    pub nlmixr2_block: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortCandidateSupport {
    pub structure: ModelStructure,
    pub eligible_subjects: usize,
    pub successful_subjects: usize,
    pub coverage: f64,
    pub mean_delta_gic: f64,
    pub median_delta_gic: f64,
    pub individual_winner_count: usize,
    pub subjects_beating_primary: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortParameterSummary {
    pub name: String,
    pub transform: String,
    pub subject_count: usize,
    pub typical_value: f64,
    pub confidence_interval_lower: f64,
    pub confidence_interval_upper: f64,
    pub between_subject_variance: f64,
    pub iiv_cv_or_relative_spread_pct: f64,
    pub cochran_q: f64,
    pub heterogeneity_p_value: f64,
    pub i_squared_pct: f64,
    pub iiv_recommended: bool,
    pub recommendation_reason: String,
}

/// Cohort-level alternative for subjects whose winning structures commute
/// except for a discrete fixed transit-stage count.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PooledTransitScreening {
    pub savic_structure: ModelStructure,
    pub fixed_stage_winner_counts: Vec<(u8, usize)>,
    pub commutable_subjects: usize,
    pub commutable_coverage: f64,
    pub savic_successful_subjects: usize,
    pub savic_coverage: f64,
    pub savic_mean_delta_gic: Option<f64>,
    pub savic_parameters: Vec<CohortParameterSummary>,
    pub is_viable_pooled_solution: bool,
    pub rationale: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortBaseModelReport {
    pub subject_count: usize,
    pub route: AdministrationRoute,
    pub model_selection_counts: Vec<(ModelStructure, usize)>,
    pub cohort_recommended_structure: ModelStructure,
    pub candidate_support: Vec<CohortCandidateSupport>,
    pub cohort_parameters: Vec<CohortParameterSummary>,
    pub pooled_transit_screening: Option<PooledTransitScreening>,
    pub subject_reports: Vec<BaseModelIdentificationReport>,
    pub screening_disclaimer: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CorpusFimEvaluationReport {
    pub total_profiles: usize,
    pub route_counts: Vec<(String, usize)>,
    pub disposition_identification_accuracy_pct: f64,
    pub overparameterization_rejection_rate_pct: f64,
    pub average_condition_number: f64,
    pub median_condition_number: f64,
    pub ie_convergence_rate_pct: f64,
    pub average_iterations_to_converge: f64,
    pub mechanism_selection_matrix: Vec<MechanismSelectionSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MechanismSelectionSummary {
    pub absorption_mechanism: String,
    pub disposition_geometry: String,
    pub elimination_mode: String,
    pub profile_count: usize,
    pub selected_base_model_counts: Vec<(String, usize)>,
    pub avg_condition_number: f64,
    pub well_identified_pct: f64,
}

pub fn default_candidate_pool(route: AdministrationRoute) -> Vec<ModelStructure> {
    let absorptions: Vec<Option<OralAbsorptionStructure>> = match route {
        AdministrationRoute::Oral => vec![
            Some(OralAbsorptionStructure::FirstOrder),
            Some(OralAbsorptionStructure::LaggedFirstOrder),
            Some(OralAbsorptionStructure::ParallelFirstOrder),
            Some(OralAbsorptionStructure::Saturable),
            Some(OralAbsorptionStructure::DoublePeak),
            Some(OralAbsorptionStructure::ZeroOrder),
            Some(OralAbsorptionStructure::MixedZeroFirstOrder),
            Some(OralAbsorptionStructure::Transit { stages: 1 }),
            Some(OralAbsorptionStructure::Transit { stages: 2 }),
            Some(OralAbsorptionStructure::Transit { stages: 3 }),
            Some(OralAbsorptionStructure::Transit { stages: 4 }),
            Some(OralAbsorptionStructure::SavicGammaTransit),
        ],
        _ => vec![None],
    };
    let mut candidates = Vec::new();
    for absorption in absorptions {
        for disposition in [
            DispositionStructure::OneCompartment,
            DispositionStructure::TwoCompartment,
            DispositionStructure::ThreeCompartment,
        ] {
            for elimination in [
                EliminationStructure::Linear,
                EliminationStructure::MichaelisMenten,
            ] {
                for ehr in [EhrStructure::None, EhrStructure::MassBalancedReservoir] {
                    candidates.push(ModelStructure {
                        route,
                        absorption,
                        disposition,
                        elimination,
                        ehr,
                    });
                }
            }
        }
    }
    candidates
}

pub fn evaluate_fim_diagnostics(
    model: &PkManifoldModel,
    times: &[f64],
    error_structure: &ResidualErrorStructure,
) -> Result<FimDiagnostics, MlError> {
    let fim = evaluate_fisher_information_matrix(model, times, error_structure)?;
    evaluate_fim_diagnostics_from_metric(model, &fim)
}

fn evaluate_fim_diagnostics_from_metric(
    model: &PkManifoldModel,
    fim: &Array2<f64>,
) -> Result<FimDiagnostics, MlError> {
    let dimension = model.parameter_dim();
    let parameters = model.parameters();
    let (eigenvalues, _) = compute_symmetric_eigenvalues(fim)?;
    let lambda_max = eigenvalues.first().copied().unwrap_or(0.0).max(1e-20);
    let lambda_min = eigenvalues.last().copied().unwrap_or(0.0).max(1e-20);
    let condition_number = (lambda_max / lambda_min).min(1e12);
    let log_det_fim = eigenvalues.iter().map(|value| value.max(1e-20).ln()).sum();
    let mut standard_errors = vec![f64::INFINITY; dimension];
    let mut relative_standard_errors_pct = vec![f64::INFINITY; dimension];
    let mut correlation_matrix = vec![vec![0.0; dimension]; dimension];
    let mut trace_inv_fim = f64::INFINITY;
    if let Ok(inverse) = invert_symmetric_metric(fim) {
        trace_inv_fim = 0.0;
        for index in 0..dimension {
            let variance = inverse[[index, index]].max(0.0);
            trace_inv_fim += variance;
            standard_errors[index] = variance.sqrt();
            relative_standard_errors_pct[index] =
                100.0 * standard_errors[index] / parameters[index].abs().max(1e-12);
        }
        for row in 0..dimension {
            for column in 0..dimension {
                correlation_matrix[row][column] =
                    if standard_errors[row] > 1e-12 && standard_errors[column] > 1e-12 {
                        (inverse[[row, column]] / (standard_errors[row] * standard_errors[column]))
                            .clamp(-1.0, 1.0)
                    } else if row == column {
                        1.0
                    } else {
                        0.0
                    };
            }
        }
    }
    let max_rse_pct = relative_standard_errors_pct
        .iter()
        .copied()
        .fold(0.0, f64::max);
    let identifiability_status = if lambda_min < 1e-12 || !condition_number.is_finite() {
        IdentifiabilityStatus::RankDeficient
    } else if condition_number >= 1e7 || max_rse_pct > 100.0 {
        IdentifiabilityStatus::Overparameterized
    } else if condition_number >= 1e4 || max_rse_pct > 50.0 {
        IdentifiabilityStatus::WeaklyIdentified
    } else {
        IdentifiabilityStatus::WellIdentified
    };
    Ok(FimDiagnostics {
        parameter_dim: dimension,
        parameter_names: model.parameter_names(),
        eigenvalues,
        condition_number,
        log_det_fim,
        trace_inv_fim,
        standard_errors,
        relative_standard_errors_pct,
        correlation_matrix,
        max_rse_pct,
        identifiability_status,
    })
}

pub fn compute_symmetric_eigenvalues(
    matrix: &Array2<f64>,
) -> Result<(Vec<f64>, Array2<f64>), MlError> {
    let (rows, columns) = matrix.dim();
    if rows != columns {
        return Err(MlError::InvalidRequest("matrix must be square".into()));
    }
    if rows == 0 {
        return Ok((Vec::new(), Array2::zeros((0, 0))));
    }
    let mut values = matrix.clone();
    let mut vectors = Array2::<f64>::eye(rows);
    for _ in 0..200 {
        let mut largest = 0.0;
        let mut pivot = (0, 0);
        for row in 0..rows {
            for column in row + 1..rows {
                if values[[row, column]].abs() > largest {
                    largest = values[[row, column]].abs();
                    pivot = (row, column);
                }
            }
        }
        if largest < 1e-14 || pivot.0 == pivot.1 {
            break;
        }
        let (p, q) = pivot;
        let theta = 0.5 * (values[[q, q]] - values[[p, p]]) / values[[p, q]];
        let tangent = if theta >= 0.0 {
            1.0 / (theta + (1.0 + theta * theta).sqrt())
        } else {
            -1.0 / (-theta + (1.0 + theta * theta).sqrt())
        };
        let cosine = 1.0 / (1.0 + tangent * tangent).sqrt();
        let sine = tangent * cosine;
        let app = values[[p, p]];
        let aqq = values[[q, q]];
        let apq = values[[p, q]];
        values[[p, p]] = app - tangent * apq;
        values[[q, q]] = aqq + tangent * apq;
        values[[p, q]] = 0.0;
        values[[q, p]] = 0.0;
        for index in 0..rows {
            if index != p && index != q {
                let aip = values[[index, p]];
                let aiq = values[[index, q]];
                values[[index, p]] = cosine * aip - sine * aiq;
                values[[p, index]] = values[[index, p]];
                values[[index, q]] = sine * aip + cosine * aiq;
                values[[q, index]] = values[[index, q]];
            }
            let vip = vectors[[index, p]];
            let viq = vectors[[index, q]];
            vectors[[index, p]] = cosine * vip - sine * viq;
            vectors[[index, q]] = sine * vip + cosine * viq;
        }
    }
    let mut pairs: Vec<(f64, usize)> = (0..rows)
        .map(|index| (values[[index, index]].max(0.0), index))
        .collect();
    pairs.sort_by(|left, right| {
        right
            .0
            .partial_cmp(&left.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut eigenvalues = Vec::with_capacity(rows);
    let mut eigenvectors = Array2::zeros((rows, rows));
    for (new_column, (value, old_column)) in pairs.into_iter().enumerate() {
        eigenvalues.push(value);
        for row in 0..rows {
            eigenvectors[[row, new_column]] = vectors[[row, old_column]];
        }
    }
    Ok((eigenvalues, eigenvectors))
}

pub fn extract_nca_anchors(
    times: &[f64],
    concentrations: &[f64],
    dose: f64,
) -> Result<NcaAnchors, MlError> {
    if times.len() != concentrations.len() || times.len() < 3 || dose <= 0.0 {
        return Err(MlError::InvalidRequest(
            "NCA anchors require matching vectors, at least three observations, and positive dose"
                .into(),
        ));
    }
    let (tmax, cmax) = times
        .iter()
        .copied()
        .zip(concentrations.iter().copied())
        .max_by(|left, right| {
            left.1
                .partial_cmp(&right.1)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or((0.0, 1e-6));
    let mut auc_last = 0.0;
    for index in 0..times.len() - 1 {
        let delta = (times[index + 1] - times[index]).max(0.0);
        let left = concentrations[index].max(0.0);
        let right = concentrations[index + 1].max(0.0);
        auc_last += if left > right && right > 1e-12 && (left - right).abs() > 1e-8 {
            delta * (left - right) / (left / right).ln()
        } else {
            delta * (left + right) * 0.5
        };
    }
    let suffix = (times.len() / 3).clamp(3, times.len().min(6));
    let start = times.len() - suffix;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut count = 0.0;
    for index in start..times.len() {
        if concentrations[index] > 1e-12 {
            let x = times[index];
            let y = concentrations[index].ln();
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
            count += 1.0;
        }
    }
    let denominator = count * sxx - sx * sx;
    let lambda_z = if count >= 2.0 && denominator.abs() > 1e-12 {
        (-(count * sxy - sx * sy) / denominator).clamp(0.001, 10.0)
    } else {
        0.1
    };
    let last = concentrations.last().copied().unwrap_or(0.0).max(1e-8);
    let auc_inf = auc_last.max(1e-8) + last / lambda_z;
    let cl_anchor = (dose / auc_inf).max(1e-4);
    let vz_anchor = (cl_anchor / lambda_z).max(1e-3);
    let ka_anchor = if tmax > 0.0 {
        let mut low = lambda_z * 1.01;
        let mut high = (lambda_z * 50.0).max(10.0);
        for _ in 0..40 {
            let middle = 0.5 * (low + high);
            let predicted_tmax = (middle / lambda_z).ln() / (middle - lambda_z);
            if predicted_tmax > tmax {
                low = middle;
            } else {
                high = middle;
            }
        }
        Some((0.5 * (low + high)).clamp(0.05, 50.0))
    } else {
        Some((2.5 * lambda_z).clamp(0.05, 50.0))
    };
    Ok(NcaAnchors {
        cmax: cmax.max(1e-6),
        tmax,
        auc_last: auc_last.max(1e-8),
        lambda_z,
        auc_inf,
        cl_anchor,
        vz_anchor,
        ka_anchor,
        two_comp_macro_constants: residual_feathering(times, concentrations, lambda_z),
    })
}

fn residual_feathering(times: &[f64], concentrations: &[f64], beta: f64) -> Option<MacroConstants> {
    if times.len() < 4 {
        return None;
    }
    let tail_start = times.len().saturating_sub(3);
    let tail: Vec<f64> = (tail_start..times.len())
        .filter_map(|index| {
            (concentrations[index] > 0.0)
                .then_some(concentrations[index] * (beta * times[index]).exp())
        })
        .collect();
    if tail.is_empty() {
        return None;
    }
    let b = tail.iter().sum::<f64>() / tail.len() as f64;
    Some(MacroConstants {
        a_amplitude: (2.0 * b).max(1e-4),
        alpha_rate: (4.0 * beta).min(50.0),
        b_amplitude: b.max(1e-4),
        beta_rate: beta,
    })
}

pub fn construct_initial_model(
    structure: ModelStructure,
    profile: &FimProfile,
    anchors: &NcaAnchors,
) -> Result<PkManifoldModel, MlError> {
    structure.validate()?;
    if structure.route != profile.administration.route {
        return Err(MlError::InvalidRequest(
            "candidate route does not match profile administration".into(),
        ));
    }
    let mut values = match structure.elimination {
        EliminationStructure::Linear => vec![anchors.cl_anchor],
        EliminationStructure::MichaelisMenten => {
            let km = (anchors.cmax * 0.5).max(1e-3);
            vec![anchors.cl_anchor * (km + anchors.cmax), km]
        }
    };
    let volume = anchors.vz_anchor.max(0.1);
    values.push(match structure.disposition {
        DispositionStructure::OneCompartment => volume,
        DispositionStructure::TwoCompartment => volume * 0.45,
        DispositionStructure::ThreeCompartment => volume * 0.30,
    });
    if structure.disposition.compartments() >= 2 {
        values.extend([anchors.cl_anchor * 0.5, volume * 0.65]);
    }
    if structure.disposition.compartments() >= 3 {
        values.extend([anchors.cl_anchor * 0.2, volume * 1.2]);
    }
    let ka = anchors.ka_anchor.unwrap_or(1.5);
    if let Some(absorption) = structure.absorption {
        match absorption {
            OralAbsorptionStructure::FirstOrder => values.push(ka),
            OralAbsorptionStructure::LaggedFirstOrder => {
                values.extend([ka, (anchors.tmax * 0.25).clamp(0.05, 12.0)]);
            }
            OralAbsorptionStructure::ParallelFirstOrder => {
                values.extend([(ka * 1.5).min(20.0), (ka * 0.4).max(0.05), 0.60]);
            }
            OralAbsorptionStructure::Saturable => {
                values.extend([profile.dose * ka, profile.dose * 0.5]);
            }
            OralAbsorptionStructure::DoublePeak => values.extend([
                (ka * 1.5).min(20.0),
                (ka * 0.4).max(0.05),
                0.60,
                (anchors.tmax * 1.8).clamp(0.5, 24.0),
            ]),
            OralAbsorptionStructure::ZeroOrder => {
                values.push((anchors.tmax * 1.2).clamp(0.25, 24.0));
            }
            OralAbsorptionStructure::MixedZeroFirstOrder => {
                values.extend([(anchors.tmax * 1.2).clamp(0.25, 24.0), ka, 0.50])
            }
            OralAbsorptionStructure::Transit { stages } => {
                values.push((ka * stages as f64).clamp(0.05, 50.0));
            }
            OralAbsorptionStructure::SavicGammaTransit => {
                values.extend([ka, 2.0, anchors.tmax.max(0.25)]);
            }
        }
    }
    if structure.ehr == EhrStructure::MassBalancedReservoir {
        values.extend([
            0.25,
            (anchors.tmax * 3.5).clamp(1.0, 36.0),
            (anchors.lambda_z * 1.8).clamp(0.05, 10.0),
        ]);
    }
    PkManifoldModel::new(
        structure,
        profile.dose,
        profile.administration.infusion_duration,
        values,
    )
}

pub fn fit_model_natural_gradient(
    initial_model: &PkManifoldModel,
    times: &[f64],
    concentrations: &[f64],
    error_structure: &ResidualErrorStructure,
    max_iterations: usize,
    tolerance: f64,
) -> Result<ModelFitResult, MlError> {
    if times.len() != concentrations.len() || times.len() <= initial_model.parameter_dim() {
        return Err(MlError::InvalidRequest(
            "sample count K must exceed parameter dimension P".into(),
        ));
    }
    let mut model = initial_model.clone();
    let mut parameters = model.parameters();
    let mut coordinates = model.unconstrained_parameters();
    let resolved_lloq = resolve_lloq(error_structure, concentrations)?;
    let mut objective = compute_negative_log_likelihood(
        &model,
        times,
        concentrations,
        error_structure,
        resolved_lloq,
    )?;
    let mut converged = false;
    let mut iterations = 0;
    for iteration in 0..max_iterations {
        iterations = iteration + 1;
        let (predictions, jacobian) = model.evaluate_concentrations_and_jacobians(times)?;
        let coordinate_scales = model.coordinate_derivative_scales();
        let mut coordinate_jacobian = jacobian.clone();
        for column in 0..parameters.len() {
            for row in 0..times.len() {
                coordinate_jacobian[[row, column]] *= coordinate_scales[column];
            }
        }
        let mut fim = Array2::<f64>::zeros((parameters.len(), parameters.len()));
        let mut gradient = vec![0.0; parameters.len()];
        for row in 0..times.len() {
            let (_, score, information, _) = observation_terms(
                concentrations[row],
                predictions[row],
                error_structure,
                resolved_lloq,
            )?;
            for column in 0..parameters.len() {
                gradient[column] += score * coordinate_jacobian[[row, column]];
                for other in 0..parameters.len() {
                    fim[[column, other]] += information
                        * coordinate_jacobian[[row, column]]
                        * coordinate_jacobian[[row, other]];
                }
            }
        }
        let step = compute_natural_gradient(&fim, &gradient)
            .unwrap_or_else(|_| gradient.iter().map(|gradient| gradient * 0.01).collect());
        let mut scale = 1.0;
        let mut accepted = None;
        for _ in 0..16 {
            let mut proposal = coordinates.clone();
            for index in 0..proposal.len() {
                proposal[index] -= scale * step[index];
            }
            if let Ok(candidate) = model.with_unconstrained_parameters(&proposal) {
                if let Ok(candidate_objective) = compute_negative_log_likelihood(
                    &candidate,
                    times,
                    concentrations,
                    error_structure,
                    resolved_lloq,
                ) {
                    if candidate_objective < objective {
                        accepted = Some((candidate, proposal, candidate_objective));
                        break;
                    }
                }
            }
            scale *= 0.5;
        }
        if let Some((candidate, proposal_coordinates, candidate_objective)) = accepted {
            let relative_change = (objective - candidate_objective) / objective.abs().max(1e-8);
            model = candidate;
            coordinates = proposal_coordinates;
            parameters = model.parameters();
            objective = candidate_objective;
            if relative_change < tolerance {
                converged = true;
                break;
            }
        } else {
            converged = iteration > 0;
            break;
        }
    }
    let objective_deviance = compute_objective_deviance(
        &model,
        times,
        concentrations,
        error_structure,
        resolved_lloq,
    )?;
    let residual_se = (objective_deviance / (times.len() - parameters.len()) as f64).sqrt();
    let log_likelihood = -objective;
    let aic = 2.0 * parameters.len() as f64 - 2.0 * log_likelihood;
    let bic = parameters.len() as f64 * (times.len() as f64).ln() - 2.0 * log_likelihood;
    let observed_metric = evaluate_observation_information_metric(
        &model,
        times,
        concentrations,
        error_structure,
        resolved_lloq,
    )?;
    let diagnostics = evaluate_fim_diagnostics_from_metric(&model, &observed_metric)?;
    let curvature = evaluate_bates_watts_curvature(&model, times, residual_se.max(1e-4)).ok();
    let mut penalty = 0.0;
    if diagnostics.condition_number > 1e4 {
        penalty += 2.0 * (diagnostics.condition_number / 1e4).ln();
    }
    if diagnostics.max_rse_pct > 50.0 {
        penalty += 4.0 * (diagnostics.max_rse_pct - 50.0) / 25.0;
    }
    if let Some(curvature) = &curvature {
        if !curvature.is_intrinsic_curvature_acceptable {
            penalty += 10.0 * (curvature.max_intrinsic_curvature - 0.3).max(0.0);
        }
    }
    Ok(ModelFitResult {
        structure: model.structure,
        parameter_names: model.parameter_names(),
        parameter_estimates: parameters,
        sample_count: times.len(),
        objective_deviance,
        residual_se,
        observation_error: error_structure.clone(),
        resolved_lloq,
        log_likelihood,
        aic,
        bic,
        gic: aic + penalty,
        fim_diagnostics: diagnostics,
        curvature_diagnostics: curvature,
        iterations,
        converged,
        model,
    })
}

fn compute_objective_deviance(
    model: &PkManifoldModel,
    times: &[f64],
    observations: &[f64],
    error: &ResidualErrorStructure,
    resolved_lloq: Option<f64>,
) -> Result<f64, MlError> {
    let predictions = model.evaluate_concentrations(times)?;
    observations
        .iter()
        .zip(predictions)
        .try_fold(0.0, |total, (observation, prediction)| {
            observation_terms(*observation, prediction, error, resolved_lloq)
                .map(|(_, _, _, deviance)| total + deviance)
        })
}

fn compute_negative_log_likelihood(
    model: &PkManifoldModel,
    times: &[f64],
    observations: &[f64],
    error: &ResidualErrorStructure,
    resolved_lloq: Option<f64>,
) -> Result<f64, MlError> {
    let predictions = model.evaluate_concentrations(times)?;
    observations
        .iter()
        .zip(predictions)
        .try_fold(0.0, |total, (observation, prediction)| {
            observation_terms(*observation, prediction, error, resolved_lloq)
                .map(|(negative_log_likelihood, _, _, _)| total + negative_log_likelihood)
        })
}

fn evaluate_observation_information_metric(
    model: &PkManifoldModel,
    times: &[f64],
    observations: &[f64],
    error: &ResidualErrorStructure,
    resolved_lloq: Option<f64>,
) -> Result<Array2<f64>, MlError> {
    let dimension = model.parameter_dim();
    let (predictions, jacobian) = model.evaluate_concentrations_and_jacobians(times)?;
    let mut metric = Array2::<f64>::zeros((dimension, dimension));
    for row in 0..times.len() {
        let (_, _, information, _) =
            observation_terms(observations[row], predictions[row], error, resolved_lloq)?;
        for left in 0..dimension {
            for right in 0..dimension {
                metric[[left, right]] +=
                    information * jacobian[[row, left]] * jacobian[[row, right]];
            }
        }
    }
    Ok(metric)
}

fn resolve_lloq(
    error: &ResidualErrorStructure,
    observations: &[f64],
) -> Result<Option<f64>, MlError> {
    let ResidualErrorStructure::LogNormal { lloq, .. } = error else {
        return Ok(None);
    };
    if let Some(value) = lloq {
        return Ok(Some(*value));
    }
    if observations.iter().all(|value| *value > 0.0) {
        return Ok(None);
    }
    observations
        .iter()
        .copied()
        .filter(|value| *value > 0.0 && value.is_finite())
        .reduce(f64::min)
        .map(|minimum| Some(0.5 * minimum))
        .ok_or_else(|| {
            MlError::InvalidRequest(
                "lognormal fitting needs at least one positive observation to resolve an inferred LLOQ"
                    .into(),
            )
        })
}

fn observation_terms(
    observation: f64,
    prediction: f64,
    error: &ResidualErrorStructure,
    resolved_lloq: Option<f64>,
) -> Result<(f64, f64, f64, f64), MlError> {
    const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;
    match error {
        ResidualErrorStructure::LogNormal { sigma_log, .. } => {
            let mean = prediction.max(1e-12);
            let censored =
                observation <= 0.0 || resolved_lloq.is_some_and(|limit| observation <= limit);
            if censored {
                let limit = resolved_lloq.ok_or_else(|| {
                    MlError::InvalidRequest("a nonpositive/BLQ observation requires an LLOQ".into())
                })?;
                let z = (limit.ln() - mean.ln()) / sigma_log;
                let log_probability = normal_log_cdf(z);
                let score = normal_inverse_mills_ratio(z) / (sigma_log * mean);
                Ok((
                    -log_probability,
                    score,
                    score * score,
                    -2.0 * log_probability,
                ))
            } else {
                if observation <= 0.0 {
                    return Err(MlError::InvalidRequest(
                        "lognormal observations must be positive unless censored".into(),
                    ));
                }
                let log_residual = observation.ln() - mean.ln();
                let standardized = log_residual / sigma_log;
                let score = -log_residual / (sigma_log * sigma_log * mean);
                Ok((
                    observation.ln()
                        + sigma_log.ln()
                        + LOG_SQRT_2_PI
                        + 0.5 * standardized * standardized,
                    score,
                    1.0 / (sigma_log * sigma_log * mean * mean),
                    standardized * standardized,
                ))
            }
        }
        _ => {
            let variance = error.variance(prediction).max(1e-12);
            let variance_derivative = match error {
                ResidualErrorStructure::Additive { .. } => 0.0,
                ResidualErrorStructure::Proportional { sigma_prop } => {
                    2.0 * sigma_prop * sigma_prop * prediction
                }
                ResidualErrorStructure::Combined { sigma_prop, .. } => {
                    2.0 * sigma_prop * sigma_prop * prediction
                }
                ResidualErrorStructure::LogNormal { .. } => unreachable!(),
            };
            let residual = observation - prediction;
            let score = -residual / variance
                + 0.5 * variance_derivative / variance * (1.0 - residual * residual / variance);
            let information = 1.0 / variance + 0.5 * (variance_derivative / variance).powi(2);
            Ok((
                0.5 * ((2.0 * std::f64::consts::PI * variance).ln()
                    + residual * residual / variance),
                score,
                information,
                residual * residual / variance,
            ))
        }
    }
}

pub fn identify_base_model(
    profile: &FimProfile,
    config: &ModelSearchConfig,
) -> Result<BaseModelIdentificationReport, MlError> {
    profile.validate()?;
    config.validate()?;
    let anchors = extract_nca_anchors(&profile.times, &profile.concentrations, profile.dose)?;
    let candidates = config
        .candidate_pool
        .clone()
        .unwrap_or_else(|| default_candidate_pool(profile.administration.route));
    let mut fits = Vec::new();
    let mut failures = Vec::new();
    for structure in candidates {
        if structure.route != profile.administration.route {
            failures.push(CandidateFitFailure {
                structure,
                structurally_eligible: false,
                reason: "candidate route does not match profile route".into(),
            });
            continue;
        }
        let dimension = structure.parameter_names().len();
        if profile.times.len() <= dimension {
            failures.push(CandidateFitFailure {
                structure,
                structurally_eligible: false,
                reason: format!(
                    "sample count {} does not exceed parameter count {dimension}",
                    profile.times.len()
                ),
            });
            continue;
        }
        let result = construct_initial_model(structure, profile, &anchors).and_then(|initial| {
            fit_model_natural_gradient(
                &initial,
                &profile.times,
                &profile.concentrations,
                &profile.residual_error(&config.error_structure),
                config.max_iterations,
                config.tolerance,
            )
        });
        match result {
            Ok(fit) if fit.gic.is_finite() => fits.push(fit),
            Ok(_) => failures.push(CandidateFitFailure {
                structure,
                structurally_eligible: true,
                reason: "fit returned a non-finite GIC".into(),
            }),
            Err(error) => failures.push(CandidateFitFailure {
                structure,
                structurally_eligible: true,
                reason: error.to_string(),
            }),
        }
    }
    fits.sort_by(|left, right| {
        left.gic
            .partial_cmp(&right.gic)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                left.parameter_estimates
                    .len()
                    .cmp(&right.parameter_estimates.len())
            })
            .then_with(|| left.structure.cmp(&right.structure))
    });
    let recommended_fit = fits.first().cloned().ok_or_else(|| {
        MlError::Reconstruction("failed to fit any eligible structural candidate".into())
    })?;
    let lrt_p_value = nested_parent(recommended_fit.structure)
        .and_then(|parent| fits.iter().find(|fit| fit.structure == parent))
        .and_then(|parent| {
            let degrees = recommended_fit
                .parameter_estimates
                .len()
                .saturating_sub(parent.parameter_estimates.len());
            let statistic = 2.0 * (recommended_fit.log_likelihood - parent.log_likelihood);
            (degrees > 0 && statistic > 0.0).then(|| chi_square_survival(statistic, degrees))
        });
    let rationale = format!(
        "Selected {} from {} successful candidates by minimum GIC ({:.3}); FIM status {:?}, condition number {:.3e}, maximum %RSE {:.1}%.",
        recommended_fit.structure,
        fits.len(),
        recommended_fit.gic,
        recommended_fit.fim_diagnostics.identifiability_status,
        recommended_fit.fim_diagnostics.condition_number,
        recommended_fit.fim_diagnostics.max_rse_pct
    );
    Ok(BaseModelIdentificationReport {
        profile_id: profile.profile_id.clone(),
        administration: profile.administration,
        dose: profile.dose,
        sample_count: profile.times.len(),
        recommended_structure: recommended_fit.structure,
        recommended_fit,
        ranked_candidates: fits,
        candidate_failures: failures,
        lrt_p_value,
        selection_rationale: rationale,
    })
}

fn nested_parent(structure: ModelStructure) -> Option<ModelStructure> {
    if structure.ehr == EhrStructure::MassBalancedReservoir {
        return Some(ModelStructure {
            ehr: EhrStructure::None,
            ..structure
        });
    }
    if structure.disposition == DispositionStructure::ThreeCompartment {
        return Some(ModelStructure {
            disposition: DispositionStructure::TwoCompartment,
            ..structure
        });
    }
    if structure.disposition == DispositionStructure::TwoCompartment {
        return Some(ModelStructure {
            disposition: DispositionStructure::OneCompartment,
            ..structure
        });
    }
    match structure.absorption {
        Some(OralAbsorptionStructure::LaggedFirstOrder) => Some(ModelStructure {
            absorption: Some(OralAbsorptionStructure::FirstOrder),
            ..structure
        }),
        Some(OralAbsorptionStructure::DoublePeak) => Some(ModelStructure {
            absorption: Some(OralAbsorptionStructure::ParallelFirstOrder),
            ..structure
        }),
        _ => None,
    }
}

pub fn provide_robust_initial_estimates(
    profile: &FimProfile,
    target_structure: ModelStructure,
    config: &ModelSearchConfig,
) -> Result<RobustInitialEstimateReport, MlError> {
    profile.validate()?;
    let anchors = extract_nca_anchors(&profile.times, &profile.concentrations, profile.dose)?;
    let initial = construct_initial_model(target_structure, profile, &anchors)?;
    let fit = fit_model_natural_gradient(
        &initial,
        &profile.times,
        &profile.concentrations,
        &profile.residual_error(&config.error_structure),
        config.max_iterations.min(15),
        config.tolerance,
    )?;
    Ok(RobustInitialEstimateReport {
        target_structure,
        nca_anchors: anchors,
        nonmem_theta_block: format_parameter_block(&fit, "NONMEM"),
        monolix_block: format_parameter_block(&fit, "Monolix"),
        pumas_block: format_parameter_block(&fit, "Pumas"),
        nlmixr2_block: format_nlmixr2_block(&fit),
        refined_fit: fit,
    })
}

pub fn format_parameter_block(fit: &ModelFitResult, target: &str) -> String {
    let mut lines = vec![format!(
        "; {target} screening initial values; confirm in an NLME fit"
    )];
    match target.to_uppercase().as_str() {
        "NONMEM" => {
            for (name, value) in fit.parameter_names.iter().zip(&fit.parameter_estimates) {
                lines.push(format!("$THETA  {value:.6}  ; {name}"));
            }
        }
        "PUMAS" => {
            lines.push("@init begin".to_string());
            for (name, value) in fit.parameter_names.iter().zip(&fit.parameter_estimates) {
                lines.push(format!("    {name} = {value:.6}"));
            }
            lines.push("@end".to_string());
        }
        _ => {
            for (name, value) in fit.parameter_names.iter().zip(&fit.parameter_estimates) {
                lines.push(format!("{name} = {value:.6}"));
            }
        }
    }
    lines.join("\n")
}

pub fn format_nlmixr2_block(fit: &ModelFitResult) -> String {
    let mut lines = vec![
        "# nlmixr2 screening initial values (ini block); confirm in an NLME fit".to_string(),
        "ini({".to_string(),
    ];
    for (name, value) in fit.parameter_names.iter().zip(&fit.parameter_estimates) {
        let clean = name.to_lowercase();
        lines.push(format!("  t_{clean} <- {value:.6}"));
    }
    lines.push("})".to_string());
    lines.join("\n")
}

pub fn format_cohort_parameter_blocks(
    parameters: &[CohortParameterSummary],
) -> (String, String, String, String) {
    let mut nonmem_lines =
        vec!["; NONMEM screening initial values; confirm in an NLME fit".to_string()];
    let mut monolix_lines =
        vec!["; Monolix screening initial values; confirm in an NLME fit".to_string()];
    let mut pumas_lines = vec![
        "; Pumas screening initial values; confirm in an NLME fit".to_string(),
        "@init begin".to_string(),
    ];
    let mut nlmixr2_lines = vec![
        "# nlmixr2 screening initial values (ini block); confirm in an NLME fit".to_string(),
        "ini({".to_string(),
    ];

    for param in parameters {
        let name = &param.name;
        let val = param.typical_value;
        nonmem_lines.push(format!("$THETA  {val:.6}  ; {name}"));
        monolix_lines.push(format!("{name} = {val:.6}"));
        pumas_lines.push(format!("    {name} = {val:.6}"));
        let clean = name.to_lowercase();
        nlmixr2_lines.push(format!("  t_{clean} <- {val:.6}"));
    }
    pumas_lines.push("@end".to_string());
    nlmixr2_lines.push("})".to_string());

    (
        nonmem_lines.join("\n"),
        monolix_lines.join("\n"),
        pumas_lines.join("\n"),
        nlmixr2_lines.join("\n"),
    )
}

pub fn identify_cohort_base_model(
    profiles: &[FimProfile],
    config: &ModelSearchConfig,
) -> Result<CohortBaseModelReport, MlError> {
    if profiles.is_empty() {
        return Err(MlError::InvalidRequest("cohort must not be empty".into()));
    }
    config.validate()?;
    let route = profiles[0].administration.route;
    if profiles
        .iter()
        .any(|profile| profile.administration.route != route)
    {
        return Err(MlError::InvalidRequest(
            "a cohort structural recommendation requires one administration route".into(),
        ));
    }
    let mut reports = Vec::with_capacity(profiles.len());
    for profile in profiles {
        reports.push(identify_base_model(profile, config)?);
    }
    let pool = config
        .candidate_pool
        .clone()
        .unwrap_or_else(|| default_candidate_pool(route));
    let mut winner_counts: BTreeMap<ModelStructure, usize> = BTreeMap::new();
    for report in &reports {
        *winner_counts
            .entry(report.recommended_structure)
            .or_default() += 1;
    }
    let mut support = Vec::new();
    for structure in pool {
        let parameter_count = structure.parameter_names().len();
        let eligible = reports
            .iter()
            .filter(|report| report.sample_count > parameter_count)
            .count();
        if eligible == 0 {
            continue;
        }
        let mut deltas = Vec::new();
        for report in &reports {
            if report.sample_count <= parameter_count {
                continue;
            }
            if let Some(fit) = report
                .ranked_candidates
                .iter()
                .find(|fit| fit.structure == structure)
            {
                deltas.push(fit.gic - report.ranked_candidates[0].gic);
            }
        }
        let successful = deltas.len();
        // Coverage is a cohort-level gate, not merely a conditional success
        // rate among profiles long enough to estimate this candidate. Using
        // `eligible` as the denominator lets a high-dimensional model fitted
        // to one unusually dense profile masquerade as 100% cohort coverage.
        let coverage = successful as f64 / reports.len() as f64;
        if successful == 0 {
            continue;
        }
        deltas.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        support.push(CohortCandidateSupport {
            structure,
            eligible_subjects: eligible,
            successful_subjects: successful,
            coverage,
            mean_delta_gic: deltas.iter().sum::<f64>() / successful as f64,
            median_delta_gic: deltas[deltas.len() / 2],
            individual_winner_count: *winner_counts.get(&structure).unwrap_or(&0),
            subjects_beating_primary: Vec::new(),
        });
    }
    support.sort_by(|left, right| {
        let left_allowed = left.coverage >= config.minimum_cohort_coverage;
        let right_allowed = right.coverage >= config.minimum_cohort_coverage;
        right_allowed
            .cmp(&left_allowed)
            .then_with(|| {
                left.mean_delta_gic
                    .partial_cmp(&right.mean_delta_gic)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                right
                    .coverage
                    .partial_cmp(&left.coverage)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| {
                left.structure
                    .parameter_names()
                    .len()
                    .cmp(&right.structure.parameter_names().len())
            })
            .then_with(|| left.structure.cmp(&right.structure))
    });
    let primary = support
        .iter()
        .find(|candidate| candidate.coverage >= config.minimum_cohort_coverage)
        .map(|candidate| candidate.structure)
        .ok_or_else(|| {
            MlError::Reconstruction(
                "no candidate met the configured cohort fit-coverage threshold".into(),
            )
        })?;
    let primary_by_subject: HashMap<&str, f64> = reports
        .iter()
        .filter_map(|report| {
            report
                .ranked_candidates
                .iter()
                .find(|fit| fit.structure == primary)
                .map(|fit| (report.profile_id.as_str(), fit.gic))
        })
        .collect();
    for candidate in &mut support {
        if candidate.structure == primary {
            continue;
        }
        candidate.subjects_beating_primary = reports
            .iter()
            .filter_map(|report| {
                let primary_gic = primary_by_subject.get(report.profile_id.as_str())?;
                let candidate_gic = report
                    .ranked_candidates
                    .iter()
                    .find(|fit| fit.structure == candidate.structure)?
                    .gic;
                (candidate_gic + config.alternative_delta_gic <= *primary_gic)
                    .then_some(report.profile_id.clone())
            })
            .collect();
    }
    let cohort_parameters = summarize_cohort_parameters(&reports, primary, config);
    let pooled_transit_screening = evaluate_pooled_transit_screening(&reports, &support, config);
    let mut counts: Vec<_> = winner_counts.into_iter().collect();
    counts.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0)));
    Ok(CohortBaseModelReport {
        subject_count: profiles.len(),
        route,
        model_selection_counts: counts,
        cohort_recommended_structure: primary,
        candidate_support: support,
        cohort_parameters,
        pooled_transit_screening,
        subject_reports: reports,
        screening_disclaimer: "This is a FIM-aware structural and IIV screening recommendation from independent subject fits, not a nonlinear mixed-effects population fit. Confirm the structure, typical values, random-effects model, and uncertainty in population-modeling software.".into(),
    })
}

fn evaluate_pooled_transit_screening(
    reports: &[BaseModelIdentificationReport],
    support: &[CohortCandidateSupport],
    config: &ModelSearchConfig,
) -> Option<PooledTransitScreening> {
    type Backbone = (
        AdministrationRoute,
        DispositionStructure,
        EliminationStructure,
        EhrStructure,
    );
    let mut groups: BTreeMap<Backbone, BTreeMap<u8, usize>> = BTreeMap::new();
    for report in reports {
        let Some(OralAbsorptionStructure::Transit { stages }) =
            report.recommended_structure.absorption
        else {
            continue;
        };
        let structure = report.recommended_structure;
        *groups
            .entry((
                structure.route,
                structure.disposition,
                structure.elimination,
                structure.ehr,
            ))
            .or_default()
            .entry(stages)
            .or_default() += 1;
    }
    let (backbone, stage_counts) = groups.into_iter().max_by(|left, right| {
        let left_count: usize = left.1.values().sum();
        let right_count: usize = right.1.values().sum();
        left_count
            .cmp(&right_count)
            .then_with(|| right.0.cmp(&left.0))
    })?;
    let commutable_subjects: usize = stage_counts.values().sum();
    let commutable_coverage = commutable_subjects as f64 / reports.len() as f64;
    if commutable_coverage < config.minimum_cohort_coverage {
        return None;
    }
    let savic_structure = ModelStructure {
        route: backbone.0,
        absorption: Some(OralAbsorptionStructure::SavicGammaTransit),
        disposition: backbone.1,
        elimination: backbone.2,
        ehr: backbone.3,
    };
    let savic_support = support
        .iter()
        .find(|candidate| candidate.structure == savic_structure);
    let savic_successful_subjects = savic_support
        .map(|candidate| candidate.successful_subjects)
        .unwrap_or(0);
    let savic_coverage = savic_support
        .map(|candidate| candidate.coverage)
        .unwrap_or(0.0);
    let viable = savic_coverage >= config.minimum_cohort_coverage;
    let savic_parameters = if viable {
        summarize_cohort_parameters(reports, savic_structure, config)
    } else {
        Vec::new()
    };
    let fixed_stage_winner_counts = stage_counts.into_iter().collect::<Vec<_>>();
    Some(PooledTransitScreening {
        savic_structure,
        fixed_stage_winner_counts,
        commutable_subjects,
        commutable_coverage,
        savic_successful_subjects,
        savic_coverage,
        savic_mean_delta_gic: savic_support.map(|candidate| candidate.mean_delta_gic),
        savic_parameters,
        is_viable_pooled_solution: viable,
        rationale: if viable {
            format!(
                "{commutable_subjects}/{} individual winners share one structural backbone and differ only in fixed transit stage count; the continuous-NN/MTT Savic model fit {savic_successful_subjects}/{} subjects and is retained as a viable pooled screening alternative.",
                reports.len(),
                reports.len(),
            )
        } else {
            format!(
                "{commutable_subjects}/{} individual winners share one structural backbone and differ only in fixed transit stage count, but the Savic model fit coverage ({:.1}%) did not meet the {:.1}% cohort gate.",
                reports.len(),
                100.0 * savic_coverage,
                100.0 * config.minimum_cohort_coverage,
            )
        },
    })
}

fn summarize_cohort_parameters(
    reports: &[BaseModelIdentificationReport],
    primary: ModelStructure,
    config: &ModelSearchConfig,
) -> Vec<CohortParameterSummary> {
    let names = primary.parameter_names();
    let transforms: Vec<_> = names
        .iter()
        .map(|name| {
            if name.starts_with("F_") {
                ParameterTransform::Logit
            } else {
                ParameterTransform::Log
            }
        })
        .collect();
    let mut summaries = Vec::new();
    for (parameter_index, name) in names.into_iter().enumerate() {
        let mut values = Vec::new();
        let mut variances = Vec::new();
        for report in reports {
            let Some(fit) = report
                .ranked_candidates
                .iter()
                .find(|fit| fit.structure == primary)
            else {
                continue;
            };
            if !fit.converged
                || fit.fim_diagnostics.identifiability_status
                    == IdentifiabilityStatus::RankDeficient
                || !fit.fim_diagnostics.relative_standard_errors_pct[parameter_index].is_finite()
                || fit.fim_diagnostics.relative_standard_errors_pct[parameter_index] > 100.0
            {
                continue;
            }
            let estimate = fit.parameter_estimates[parameter_index];
            let standard_error = fit.fim_diagnostics.standard_errors[parameter_index];
            let (transformed, variance) = match transforms[parameter_index] {
                ParameterTransform::Log => (
                    (estimate.max(1e-12)).ln(),
                    (standard_error / estimate.max(1e-12)).powi(2),
                ),
                ParameterTransform::Logit => {
                    let bounded = estimate.clamp(1e-8, 1.0 - 1e-8);
                    (
                        (bounded / (1.0 - bounded)).ln(),
                        (standard_error / (bounded * (1.0 - bounded))).powi(2),
                    )
                }
            };
            if transformed.is_finite() && variance.is_finite() && variance > 0.0 {
                values.push(transformed);
                variances.push(variance.max(1e-12));
            }
        }
        let count = values.len();
        if count < 2 {
            summaries.push(insufficient_parameter_summary(
                name,
                transforms[parameter_index],
                count,
            ));
            continue;
        }
        let fixed_weights: Vec<_> = variances.iter().map(|variance| 1.0 / variance).collect();
        let fixed_mean = weighted_mean(&values, &fixed_weights);
        let q: f64 = values
            .iter()
            .zip(&fixed_weights)
            .map(|(value, weight)| weight * (value - fixed_mean).powi(2))
            .sum();
        let degrees = count - 1;
        let p_value = chi_square_survival(q, degrees);
        let i_squared = if q > 0.0 {
            (100.0 * (q - degrees as f64).max(0.0) / q).clamp(0.0, 100.0)
        } else {
            0.0
        };
        let tau_squared = reml_tau_squared(&values, &variances);
        let random_weights: Vec<_> = variances
            .iter()
            .map(|variance| 1.0 / (variance + tau_squared))
            .collect();
        let mean = weighted_mean(&values, &random_weights);
        let mean_se = (1.0 / random_weights.iter().sum::<f64>()).sqrt();
        let back_transform = |value: f64| match transforms[parameter_index] {
            ParameterTransform::Log => value.exp(),
            ParameterTransform::Logit => logistic(value),
        };
        let typical = back_transform(mean);
        let lower = back_transform(mean - 1.96 * mean_se);
        let upper = back_transform(mean + 1.96 * mean_se);
        let practical_variability = match transforms[parameter_index] {
            ParameterTransform::Log => 100.0 * (tau_squared.exp() - 1.0).max(0.0).sqrt(),
            ParameterTransform::Logit => {
                let spread_lower = logistic(mean - tau_squared.sqrt());
                let spread_upper = logistic(mean + tau_squared.sqrt());
                100.0 * (spread_upper - spread_lower) / (2.0 * typical.max(1e-8))
            }
        };
        let enough = count >= config.iiv_minimum_subjects;
        let significant = p_value < config.iiv_heterogeneity_alpha;
        let substantial = i_squared >= config.iiv_minimum_i_squared_pct;
        let practical = practical_variability >= config.iiv_minimum_practical_variability_pct;
        let recommended = enough && significant && substantial && practical;
        summaries.push(CohortParameterSummary {
            name,
            transform: match transforms[parameter_index] { ParameterTransform::Log => "log", ParameterTransform::Logit => "logit" }.into(),
            subject_count: count,
            typical_value: typical,
            confidence_interval_lower: lower,
            confidence_interval_upper: upper,
            between_subject_variance: tau_squared,
            iiv_cv_or_relative_spread_pct: practical_variability,
            cochran_q: q,
            heterogeneity_p_value: p_value,
            i_squared_pct: i_squared,
            iiv_recommended: recommended,
            recommendation_reason: format!(
                "reliable subjects={count} (need {}); heterogeneity p={p_value:.4}; I2={i_squared:.1}% (need {:.1}%); practical variability={practical_variability:.1}% (need {:.1}%)",
                config.iiv_minimum_subjects,
                config.iiv_minimum_i_squared_pct,
                config.iiv_minimum_practical_variability_pct
            ),
        });
    }
    summaries
}

fn insufficient_parameter_summary(
    name: String,
    transform: ParameterTransform,
    count: usize,
) -> CohortParameterSummary {
    CohortParameterSummary {
        name,
        transform: match transform {
            ParameterTransform::Log => "log",
            ParameterTransform::Logit => "logit",
        }
        .into(),
        subject_count: count,
        typical_value: f64::NAN,
        confidence_interval_lower: f64::NAN,
        confidence_interval_upper: f64::NAN,
        between_subject_variance: f64::NAN,
        iiv_cv_or_relative_spread_pct: f64::NAN,
        cochran_q: f64::NAN,
        heterogeneity_p_value: f64::NAN,
        i_squared_pct: f64::NAN,
        iiv_recommended: false,
        recommendation_reason: "insufficient reliable subject fits".into(),
    }
}

fn weighted_mean(values: &[f64], weights: &[f64]) -> f64 {
    values
        .iter()
        .zip(weights)
        .map(|(value, weight)| value * weight)
        .sum::<f64>()
        / weights.iter().sum::<f64>().max(1e-20)
}

fn reml_tau_squared(values: &[f64], variances: &[f64]) -> f64 {
    let arithmetic_mean = values.iter().sum::<f64>() / values.len() as f64;
    let sample_variance = values
        .iter()
        .map(|value| (value - arithmetic_mean).powi(2))
        .sum::<f64>()
        / (values.len() - 1) as f64;
    let upper = (sample_variance * 8.0).max(1e-6);
    let objective = |tau: f64| {
        let weights: Vec<_> = variances
            .iter()
            .map(|variance| 1.0 / (variance + tau))
            .collect();
        let mean = weighted_mean(values, &weights);
        0.5 * (variances
            .iter()
            .map(|variance| (variance + tau).ln())
            .sum::<f64>()
            + weights.iter().sum::<f64>().ln()
            + values
                .iter()
                .zip(&weights)
                .map(|(value, weight)| weight * (value - mean).powi(2))
                .sum::<f64>())
    };
    let ratio = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut left = 0.0;
    let mut right = upper;
    let mut c = right - ratio * (right - left);
    let mut d = left + ratio * (right - left);
    for _ in 0..80 {
        if objective(c) < objective(d) {
            right = d;
            d = c;
            c = right - ratio * (right - left);
        } else {
            left = c;
            c = d;
            d = left + ratio * (right - left);
        }
    }
    let estimate = 0.5 * (left + right);
    if objective(0.0) <= objective(estimate) {
        0.0
    } else {
        estimate
    }
}

fn logistic(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn chi_square_survival(value: f64, degrees: usize) -> f64 {
    if value <= 0.0 || degrees == 0 {
        return 1.0;
    }
    match degrees {
        1 => {
            let z = value.sqrt();
            (2.0 * (1.0 - 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2)))).clamp(0.0, 1.0)
        }
        2 => (-0.5 * value).exp().clamp(0.0, 1.0),
        _ => {
            let degrees = degrees as f64;
            let z = ((value / degrees).cbrt() - (1.0 - 2.0 / (9.0 * degrees)))
                / (2.0 / (9.0 * degrees)).sqrt();
            (1.0 - 0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))).clamp(0.0, 1.0)
        }
    }
}

fn erf(value: f64) -> f64 {
    let sign = if value < 0.0 { -1.0 } else { 1.0 };
    let x = value.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    let polynomial = t
        * (0.254829592
            + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    sign * (1.0 - polynomial * (-x * x).exp())
}

/// Corpus-level smoke assessment. The exhaustive default pool is deliberately
/// reduced to its linear/no-EHR slice here; exhaustive mechanism recovery is
/// exercised by the dedicated calibration suite.
pub fn evaluate_corpus_fim_analysis(
    corpus: &SyntheticCorpus,
) -> Result<CorpusFimEvaluationReport, MlError> {
    let mut route_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut evaluated = 0;
    let mut correct = 0;
    let mut one_comp_truth = 0;
    let mut one_comp_selected = 0;
    let mut conditions = Vec::new();
    let mut iterations = Vec::new();
    let mut converged = 0;
    let mut mechanism: BTreeMap<(String, String, String), Vec<BaseModelIdentificationReport>> =
        BTreeMap::new();
    for (index, truth) in corpus.profiles.iter().enumerate() {
        let route = match corpus.observed.metadata.route[index] {
            opnca_types::Route::IntravenousBolus => AdministrationRoute::IvBolus,
            opnca_types::Route::Extravascular => AdministrationRoute::Oral,
            opnca_types::Route::IntravenousInfusion => AdministrationRoute::Infusion,
        };
        *route_counts.entry(route.to_string()).or_default() += 1;
        let times_row = corpus.observed.actual_time.row(index);
        let concentrations_row = corpus.observed.concentration.row(index);
        let (times, concentrations): (Vec<_>, Vec<_>) = times_row
            .iter()
            .zip(concentrations_row.iter())
            .filter(|(time, concentration)| {
                time.is_finite()
                    && **time >= 0.0
                    && concentration.is_finite()
                    && **concentration >= 0.0
            })
            .map(|(time, concentration)| (*time, *concentration))
            .unzip();
        if times.len() < 4 {
            continue;
        }
        let administration = match route {
            AdministrationRoute::IvBolus => Administration::iv_bolus(),
            AdministrationRoute::Oral => Administration::oral(),
            AdministrationRoute::Infusion => {
                Administration::infusion(truth.infusion_duration.max(0.1))?
            }
        };
        let mut pool = default_candidate_pool(route);
        pool.retain(|candidate| {
            candidate.elimination == EliminationStructure::Linear
                && candidate.ehr == EhrStructure::None
        });
        let config = ModelSearchConfig {
            candidate_pool: Some(pool),
            max_iterations: 8,
            ..Default::default()
        };
        let profile = FimProfile {
            profile_id: format!("corpus-{index}"),
            times,
            concentrations,
            dose: corpus.observed.metadata.dose[[index, 0]].max(10.0),
            administration,
            lloq: None,
        };
        let Ok(report) = identify_base_model(&profile, &config) else {
            continue;
        };
        evaluated += 1;
        conditions.push(report.recommended_fit.fim_diagnostics.condition_number);
        iterations.push(report.recommended_fit.iterations as f64);
        if report.recommended_fit.converged {
            converged += 1;
        }
        let selected = report.recommended_structure.disposition;
        let true_one = truth.disposition_model == DispositionModel::OneCompartment;
        if true_one {
            one_comp_truth += 1;
            if selected == DispositionStructure::OneCompartment {
                one_comp_selected += 1;
            }
        }
        let disposition_match = match truth.disposition_model {
            DispositionModel::OneCompartment => selected == DispositionStructure::OneCompartment,
            DispositionModel::TwoCompartment => selected == DispositionStructure::TwoCompartment,
            DispositionModel::ThreeCompartment | DispositionModel::TriExponential => {
                selected == DispositionStructure::ThreeCompartment
            }
        };
        if disposition_match {
            correct += 1;
        }
        mechanism
            .entry((
                format!("{:?}", truth.absorption_model),
                format!("{:?}", truth.disposition_model),
                format!("{:?}", truth.elimination_model),
            ))
            .or_default()
            .push(report);
    }
    conditions.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let mechanism_selection_matrix = mechanism
        .into_iter()
        .map(|((absorption, disposition, elimination), reports)| {
            let mut counts: BTreeMap<String, usize> = BTreeMap::new();
            let mut condition_sum = 0.0;
            let mut well = 0;
            for report in &reports {
                *counts
                    .entry(report.recommended_structure.to_string())
                    .or_default() += 1;
                condition_sum += report.recommended_fit.fim_diagnostics.condition_number;
                if report
                    .recommended_fit
                    .fim_diagnostics
                    .identifiability_status
                    == IdentifiabilityStatus::WellIdentified
                {
                    well += 1;
                }
            }
            MechanismSelectionSummary {
                absorption_mechanism: absorption,
                disposition_geometry: disposition,
                elimination_mode: elimination,
                profile_count: reports.len(),
                selected_base_model_counts: counts.into_iter().collect(),
                avg_condition_number: condition_sum / reports.len() as f64,
                well_identified_pct: 100.0 * well as f64 / reports.len() as f64,
            }
        })
        .collect();
    Ok(CorpusFimEvaluationReport {
        total_profiles: evaluated,
        route_counts: route_counts.into_iter().collect(),
        disposition_identification_accuracy_pct: 100.0 * correct as f64 / evaluated.max(1) as f64,
        overparameterization_rejection_rate_pct: 100.0 * one_comp_selected as f64
            / one_comp_truth.max(1) as f64,
        average_condition_number: conditions.iter().sum::<f64>() / conditions.len().max(1) as f64,
        median_condition_number: conditions.get(conditions.len() / 2).copied().unwrap_or(0.0),
        ie_convergence_rate_pct: 100.0 * converged as f64 / evaluated.max(1) as f64,
        average_iterations_to_converge: iterations.iter().sum::<f64>()
            / iterations.len().max(1) as f64,
        mechanism_selection_matrix,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn obs(time: f64, concentration: Option<f64>, state: ObservationState) -> FimObservation {
        FimObservation {
            time,
            concentration,
            state,
        }
    }

    #[test]
    fn from_observations_drops_excluded_missing_and_predose_and_counts_them() {
        use ObservationState::*;
        let rows = [
            obs(1.0, Some(8.0), Quantified),
            obs(-0.25, Some(0.3), Quantified), // predose, retained: omitted and counted
            obs(0.0, Some(0.0), Excluded),
            obs(2.0, None, Missing),
            obs(4.0, None, Blq),
            obs(0.5, Some(9.0), Quantified),
            obs(3.0, Some(7.0), Excluded),
        ];
        let (profile, accounting) = FimProfile::from_observations(
            "TA-001",
            100.0,
            Administration::iv_bolus(),
            Some(0.5),
            &rows,
            PredosePolicy::Omit,
        )
        .unwrap();
        // Sorted by time, predose never moved to t = 0, BLQ kept as a censored 0 at the LLOQ.
        assert_eq!(profile.times, vec![0.5, 1.0, 4.0]);
        assert_eq!(profile.concentrations, vec![9.0, 8.0, 0.0]);
        assert_eq!(profile.lloq, Some(0.5));
        assert_eq!(
            accounting,
            FimAccounting {
                supplied: 7,
                retained: 3,
                excluded: 2,
                missing: 1,
                predose: 1,
                blq: 1,
            }
        );
        profile.validate().unwrap();
    }

    #[test]
    fn from_observations_never_invents_values() {
        use ObservationState::*;
        let build = |rows: &[FimObservation], lloq, predose| {
            FimProfile::from_observations(
                "TA-002",
                50.0,
                Administration::oral(),
                lloq,
                rows,
                predose,
            )
        };
        // A BLQ row without an LLOQ is an error, not an LLOQ/2 guess.
        let err = build(&[obs(1.0, None, Blq)], None, PredosePolicy::Omit)
            .unwrap_err()
            .to_string();
        assert!(err.contains("TA-002") && err.contains("LLOQ"), "{err}");
        // A quantified row with a blank concentration is an error, not a zero.
        assert!(build(&[obs(1.0, None, Quantified)], None, PredosePolicy::Omit).is_err());
        // The strict predose policy refuses a retained predose row...
        let err = build(
            &[obs(-0.25, Some(0.2), Quantified)],
            None,
            PredosePolicy::Error,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("predose"), "{err}");
        // ...but an excluded predose row is simply excluded under either policy.
        let (profile, accounting) = build(
            &[
                obs(-0.25, Some(0.2), Excluded),
                obs(1.0, Some(3.0), Quantified),
            ],
            None,
            PredosePolicy::Error,
        )
        .unwrap();
        assert_eq!(profile.times, vec![1.0]);
        assert_eq!((accounting.excluded, accounting.predose), (1, 0));
    }

    #[test]
    fn profile_lloq_replaces_the_configured_lloq_for_lognormal_only() {
        let mut profile = FimProfile {
            profile_id: "p".into(),
            times: vec![1.0, 2.0, 3.0],
            concentrations: vec![5.0, 3.0, 1.0],
            dose: 10.0,
            administration: Administration::iv_bolus(),
            lloq: Some(0.8),
        };
        let configured = ResidualErrorStructure::LogNormal {
            sigma_log: 0.3,
            lloq: Some(0.1),
        };
        assert_eq!(
            profile.residual_error(&configured),
            ResidualErrorStructure::LogNormal {
                sigma_log: 0.3,
                lloq: Some(0.8)
            }
        );
        profile.lloq = None;
        assert_eq!(profile.residual_error(&configured), configured);
        profile.lloq = Some(0.8);
        let additive = ResidualErrorStructure::Additive { sigma_add: 0.2 };
        assert_eq!(profile.residual_error(&additive), additive);
    }

    #[test]
    fn exhaustive_candidate_counts_are_stable() {
        assert_eq!(
            default_candidate_pool(AdministrationRoute::IvBolus).len(),
            12
        );
        assert_eq!(
            default_candidate_pool(AdministrationRoute::Infusion).len(),
            12
        );
        assert_eq!(default_candidate_pool(AdministrationRoute::Oral).len(), 144);
    }

    #[test]
    fn reml_detects_signal_beyond_fim_noise() {
        let values = [-0.4, -0.2, 0.0, 0.2, 0.4, 0.6];
        let low_noise = [0.001; 6];
        let high_noise = [1.0; 6];
        assert!(reml_tau_squared(&values, &low_noise) > 0.01);
        assert_eq!(reml_tau_squared(&values, &high_noise), 0.0);
    }

    #[test]
    fn eigenvalues_are_sorted() {
        let matrix = Array2::from_shape_vec((2, 2), vec![3.0, 1.0, 1.0, 2.0]).unwrap();
        let (values, _) = compute_symmetric_eigenvalues(&matrix).unwrap();
        assert!(values[0] >= values[1] && values[1] > 0.0);
        assert!((values.iter().sum::<f64>() - 5.0).abs() < 1e-10);
    }

    #[test]
    fn lognormal_is_the_default_observation_model() {
        assert!(matches!(
            ModelSearchConfig::default().error_structure,
            ResidualErrorStructure::LogNormal {
                sigma_log: 0.10,
                lloq: None
            }
        ));
    }

    #[test]
    fn lognormal_positive_and_censored_terms_have_expected_direction() {
        let error = ResidualErrorStructure::LogNormal {
            sigma_log: 0.20,
            lloq: None,
        };
        let resolved = resolve_lloq(&error, &[2.0, 0.0, 0.4]).unwrap();
        assert_eq!(resolved, Some(0.2));
        let matching = observation_terms(2.0, 2.0, &error, resolved).unwrap().0;
        let mismatching = observation_terms(2.0, 1.0, &error, resolved).unwrap().0;
        assert!(matching < mismatching);
        let censored_low_prediction = observation_terms(0.0, 0.05, &error, resolved).unwrap().0;
        let censored_high_prediction = observation_terms(0.0, 2.0, &error, resolved).unwrap().0;
        assert!(censored_low_prediction < censored_high_prediction);
    }

    #[test]
    fn normal_observation_models_remain_explicit_options() {
        for error in [
            ResidualErrorStructure::Additive { sigma_add: 0.1 },
            ResidualErrorStructure::Proportional { sigma_prop: 0.1 },
            ResidualErrorStructure::Combined {
                sigma_add: 0.05,
                sigma_prop: 0.1,
            },
        ] {
            error.validate().unwrap();
            let terms = observation_terms(1.1, 1.0, &error, None).unwrap();
            assert!(terms.0.is_finite() && terms.1.is_finite() && terms.2 > 0.0);
        }
    }
}
