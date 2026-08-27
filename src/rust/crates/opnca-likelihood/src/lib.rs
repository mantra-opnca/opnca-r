//! Tensor-native censored likelihood machinery (spec §7.7, §8.4-§8.7).
//!
//! Supplied-parameter evaluation, bounded fitting, OLS-prescreened tiled terminal
//! fitting, and counter-addressed tiled multiple imputation are implemented. Local
//! evaluation scans time as the bounded sequential axis
//! and updates all retained lanes at each step; occasion evaluation reduces the
//! profile axis for every retained occasion. Optimizer/backtracking and candidate-tile
//! iterations are allowed global control-flow axes. No production path dispatches a
//! separate optimizer or NCA computation per profile.

mod imputation;
pub mod numerics;
mod optimizer;
mod terminal;

use ndarray::Array2;
use opnca_types::BatchInput;
use thiserror::Error;

pub use imputation::{
    build_imputation_tile, fit_occasion_imputation_model, ImputationModelBatch, ImputationTile,
    MultipleImputationConfig,
};
pub use numerics::{lognormal_left_censored_mean, normal_inverse_mills_ratio, normal_log_cdf};
pub use optimizer::{
    fit_local_censored, fit_occasion_censored, BoundedOptimizerConfig, ConvergenceDiagnosticsBatch,
    LocalCensoredFitBatch, OccasionCensoredFitBatch, ParameterBounds,
};
pub use terminal::{
    fit_censored_terminal_candidates, prescreen_terminal_candidates, CensoredTerminalConfig,
    CensoredTerminalFitBatch, LikelihoodCriterion, TerminalPrescreenBatch,
};

const LOG_SQRT_2_PI: f64 = 0.918_938_533_204_672_7;

#[derive(Debug, Error, PartialEq)]
pub enum LikelihoodError {
    #[error("shape mismatch for {name}: expected {expected:?}, got {got:?}")]
    ShapeMismatch {
        name: &'static str,
        expected: (usize, usize),
        got: (usize, usize),
    },
    #[error("censored likelihood requires an LLOQ tensor when an active BLQ cell is present")]
    MissingLloq,
    #[error("invalid {field} at profile {profile}, time index {time}")]
    InvalidCell {
        field: &'static str,
        profile: usize,
        time: usize,
    },
    #[error("occasion likelihood requires nominal-time labels")]
    MissingNominalTime,
    #[error("column {time} does not represent one common nominal occasion")]
    MisalignedNominalOccasion { time: usize },
    #[error("invalid bounded-optimizer configuration: {0}")]
    InvalidOptimizerConfig(&'static str),
    #[error("invalid multiple-imputation configuration: {0}")]
    InvalidImputationConfig(&'static str),
    #[error("occasion {time} cannot support the requested imputation model: {reason}")]
    ImputationModelUnavailable { time: usize, reason: &'static str },
}

/// Parameters for the local model `log(C_it) = intercept_i + slope_i A_it + error`.
/// Every field is `[profile, 1]`; `sigma` is the log-scale residual standard deviation.
#[derive(Debug, Clone)]
pub struct LocalModelParameters {
    pub intercept: Array2<f64>,
    pub slope: Array2<f64>,
    pub sigma: Array2<f64>,
}

/// Parameters for a common nominal-occasion model. Every field is `[1, time]` and
/// each column must correspond to the same nominal occasion across profiles.
#[derive(Debug, Clone)]
pub struct OccasionModelParameters {
    pub mean: Array2<f64>,
    pub sigma: Array2<f64>,
}

/// Likelihood values plus conservative structural-identifiability diagnostics.
/// `structurally_identifiable` requires enough *quantifiable* observations to identify
/// the stated free parameters without relying on possibly weak all-censored tails.
#[derive(Debug, Clone)]
pub struct CensoredLikelihoodBatch {
    pub log_likelihood: Array2<f64>,
    pub observed_count: Array2<usize>,
    pub blq_count: Array2<usize>,
    pub structurally_identifiable: Array2<bool>,
    pub finite: Array2<bool>,
}

fn require_shape<T>(
    name: &'static str,
    value: &Array2<T>,
    expected: (usize, usize),
) -> Result<(), LikelihoodError> {
    if value.dim() != expected {
        return Err(LikelihoodError::ShapeMismatch {
            name,
            expected,
            got: value.dim(),
        });
    }
    Ok(())
}

pub(crate) fn validate_batch_shapes(batch: &BatchInput) -> Result<(usize, usize), LikelihoodError> {
    let shape = batch.concentration.dim();
    require_shape("actual_time", &batch.actual_time, shape)?;
    require_shape("structural", &batch.structural, shape)?;
    require_shape("observed", &batch.observed, shape)?;
    require_shape("blq", &batch.blq, shape)?;
    require_shape("missing", &batch.missing, shape)?;
    require_shape("excluded", &batch.excluded, shape)?;
    if let Some(lloq) = &batch.lloq {
        require_shape("lloq", lloq, shape)?;
    }
    Ok(shape)
}

pub(crate) fn active_observed(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.observed[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.blq[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

pub(crate) fn active_blq(batch: &BatchInput, profile: usize, time: usize) -> bool {
    batch.blq[[profile, time]]
        && !batch.structural[[profile, time]]
        && !batch.missing[[profile, time]]
        && !batch.excluded[[profile, time]]
}

fn contribution(
    batch: &BatchInput,
    profile: usize,
    time: usize,
    mean: f64,
    sigma: f64,
) -> Result<Option<(f64, bool)>, LikelihoodError> {
    let is_observed = active_observed(batch, profile, time);
    let is_blq = active_blq(batch, profile, time);
    // Inactive branches must not create domain errors (spec §4). Structural,
    // missing, and excluded cells may legitimately carry placeholder numeric values.
    if !is_observed && !is_blq {
        return Ok(None);
    }
    if !mean.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(LikelihoodError::InvalidCell {
            field: "model parameter",
            profile,
            time,
        });
    }
    if is_observed {
        let concentration = batch.concentration[[profile, time]];
        if !concentration.is_finite() || concentration <= 0.0 {
            return Err(LikelihoodError::InvalidCell {
                field: "observed concentration",
                profile,
                time,
            });
        }
        let residual = (concentration.ln() - mean) / sigma;
        return Ok(Some((
            -sigma.ln() - 0.5 * residual * residual - LOG_SQRT_2_PI,
            true,
        )));
    }
    if is_blq {
        let lloq = batch.lloq.as_ref().ok_or(LikelihoodError::MissingLloq)?[[profile, time]];
        if !lloq.is_finite() || lloq <= 0.0 {
            return Err(LikelihoodError::InvalidCell {
                field: "LLOQ",
                profile,
                time,
            });
        }
        return Ok(Some((normal_log_cdf((lloq.ln() - mean) / sigma), false)));
    }
    unreachable!("active contribution state checked above")
}

/// Evaluate one censored local log-linear model per profile as a whole-batch time scan.
pub fn local_log_likelihood(
    batch: &BatchInput,
    parameters: &LocalModelParameters,
) -> Result<CensoredLikelihoodBatch, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let parameter_shape = (n_profiles, 1);
    require_shape("intercept", &parameters.intercept, parameter_shape)?;
    require_shape("slope", &parameters.slope, parameter_shape)?;
    require_shape("sigma", &parameters.sigma, parameter_shape)?;

    let mut log_likelihood = Array2::zeros((n_profiles, 1));
    let mut observed_count = Array2::zeros((n_profiles, 1));
    let mut blq_count = Array2::zeros((n_profiles, 1));
    let mut first_observed_time = vec![f64::NAN; n_profiles];
    let mut last_observed_time = vec![f64::NAN; n_profiles];

    // Time is the scan axis. Each step updates the entire retained profile axis; the
    // function never calls a one-profile scientific computation.
    for time in 0..n_time {
        for profile in 0..n_profiles {
            let mean = parameters.intercept[[profile, 0]]
                + parameters.slope[[profile, 0]] * batch.actual_time[[profile, time]];
            if let Some((value, is_observed)) =
                contribution(batch, profile, time, mean, parameters.sigma[[profile, 0]])?
            {
                log_likelihood[[profile, 0]] += value;
                if is_observed {
                    observed_count[[profile, 0]] += 1;
                    let actual_time = batch.actual_time[[profile, time]];
                    if first_observed_time[profile].is_nan() {
                        first_observed_time[profile] = actual_time;
                    }
                    last_observed_time[profile] = actual_time;
                } else {
                    blq_count[[profile, 0]] += 1;
                }
            }
        }
    }

    let structurally_identifiable = Array2::from_shape_fn((n_profiles, 1), |(profile, _)| {
        observed_count[[profile, 0]] >= 3
            && first_observed_time[profile].is_finite()
            && last_observed_time[profile] > first_observed_time[profile]
    });
    let finite = log_likelihood.mapv(f64::is_finite);
    Ok(CensoredLikelihoodBatch {
        log_likelihood,
        observed_count,
        blq_count,
        structurally_identifiable,
        finite,
    })
}

/// Evaluate one censored normal model per aligned nominal occasion. This is a cohort
/// reduction over profiles; actual times remain untouched for downstream NCA.
pub fn occasion_log_likelihood(
    batch: &BatchInput,
    parameters: &OccasionModelParameters,
) -> Result<CensoredLikelihoodBatch, LikelihoodError> {
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let parameter_shape = (1, n_time);
    require_shape("occasion mean", &parameters.mean, parameter_shape)?;
    require_shape("occasion sigma", &parameters.sigma, parameter_shape)?;
    let nominal_time = batch
        .nominal_time
        .as_ref()
        .ok_or(LikelihoodError::MissingNominalTime)?;
    require_shape("nominal_time", nominal_time, (n_profiles, n_time))?;

    let mut log_likelihood = Array2::zeros((1, n_time));
    let mut observed_count = Array2::zeros((1, n_time));
    let mut blq_count = Array2::zeros((1, n_time));
    for time in 0..n_time {
        let mut occasion_label: Option<f64> = None;
        for profile in 0..n_profiles {
            if !active_observed(batch, profile, time) && !active_blq(batch, profile, time) {
                continue;
            }
            let label = nominal_time[[profile, time]];
            if !label.is_finite()
                || occasion_label
                    .map(|expected| label != expected)
                    .unwrap_or(false)
            {
                return Err(LikelihoodError::MisalignedNominalOccasion { time });
            }
            occasion_label = Some(label);
            if let Some((value, is_observed)) = contribution(
                batch,
                profile,
                time,
                parameters.mean[[0, time]],
                parameters.sigma[[0, time]],
            )? {
                log_likelihood[[0, time]] += value;
                if is_observed {
                    observed_count[[0, time]] += 1;
                } else {
                    blq_count[[0, time]] += 1;
                }
            }
        }
    }
    let structurally_identifiable = observed_count.mapv(|count| count >= 2);
    let finite = log_likelihood.mapv(f64::is_finite);
    Ok(CensoredLikelihoodBatch {
        log_likelihood,
        observed_count,
        blq_count,
        structurally_identifiable,
        finite,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn batch() -> BatchInput {
        BatchInput {
            concentration: array![[10.0, 5.0, 0.0, 1.0], [8.0, 0.0, 2.0, 1.0]],
            actual_time: array![[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]],
            nominal_time: Some(array![[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, 3.0]]),
            structural: Array2::from_elem((2, 4), false),
            observed: array![[true, true, false, true], [true, false, true, true]],
            blq: array![[false, false, true, false], [false, true, false, false]],
            missing: Array2::from_elem((2, 4), false),
            excluded: Array2::from_elem((2, 4), false),
            lloq: Some(Array2::from_elem((2, 4), 3.0)),
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("A".into()), ProfileId("B".into())],
                dose: Array2::from_elem((2, 1), 1.0),
                route: vec![Route::Extravascular; 2],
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
        }
    }

    #[test]
    fn local_and_occasion_likelihoods_count_censored_states() {
        let batch = batch();
        let local = local_log_likelihood(
            &batch,
            &LocalModelParameters {
                intercept: array![[10.0_f64.ln()], [8.0_f64.ln()]],
                slope: array![[-0.7], [-0.7]],
                sigma: array![[0.5], [0.5]],
            },
        )
        .unwrap();
        assert_eq!(local.observed_count, array![[3], [3]]);
        assert_eq!(local.blq_count, array![[1], [1]]);
        assert!(local.structurally_identifiable.iter().all(|&x| x));
        assert!(local.finite.iter().all(|&x| x));

        let occasion = occasion_log_likelihood(
            &batch,
            &OccasionModelParameters {
                mean: array![[9.0_f64.ln(), 4.0_f64.ln(), 2.0_f64.ln(), 1.0]],
                sigma: Array2::from_elem((1, 4), 0.5),
            },
        )
        .unwrap();
        assert_eq!(occasion.observed_count, array![[2, 1, 1, 2]]);
        assert_eq!(occasion.blq_count, array![[0, 1, 1, 0]]);
        assert_eq!(
            occasion.structurally_identifiable,
            array![[true, false, false, true]]
        );
    }

    #[test]
    fn occasion_rejects_columns_that_are_not_common_nominal_labels() {
        let mut batch = batch();
        batch.nominal_time.as_mut().unwrap()[[1, 2]] = 2.5;
        let error = occasion_log_likelihood(
            &batch,
            &OccasionModelParameters {
                mean: Array2::zeros((1, 4)),
                sigma: Array2::ones((1, 4)),
            },
        )
        .unwrap_err();
        assert_eq!(
            error,
            LikelihoodError::MisalignedNominalOccasion { time: 2 }
        );
    }

    #[test]
    fn inactive_structural_placeholders_do_not_trigger_domain_errors() {
        let mut batch = batch();
        batch.structural[[0, 3]] = true;
        batch.observed[[0, 3]] = false;
        batch.actual_time[[0, 3]] = f64::NAN;
        batch.concentration[[0, 3]] = f64::NAN;
        let output = local_log_likelihood(
            &batch,
            &LocalModelParameters {
                intercept: array![[10.0_f64.ln()], [8.0_f64.ln()]],
                slope: array![[-0.7], [-0.7]],
                sigma: array![[0.5], [0.5]],
            },
        )
        .unwrap();
        assert_eq!(output.observed_count[[0, 0]], 2);
        assert!(output.log_likelihood[[0, 0]].is_finite());
    }
}
