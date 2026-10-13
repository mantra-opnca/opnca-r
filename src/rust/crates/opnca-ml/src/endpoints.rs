//! Typed NCA-summary evidence supplied to the reconstruction model.
//!
//! These values are derived from the same observations as the concentration context;
//! they are not independent labels. Keeping their source and interval availability
//! explicit prevents downstream code from treating them as additional measurements.

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{IntegrationMethod, IntegrationPolicy};
use opnca_tensor_engine::TensorEngine;
use opnca_types::BatchInput;
use serde::{Deserialize, Serialize};

use crate::MlError;

pub const ENDPOINT_COUNT: usize = 5;
pub const ENDPOINT_INPUT_FEATURES: usize = ENDPOINT_COUNT * 5 + 2;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EndpointMetric {
    AucLast,
    Cmax,
    Tmax,
    AumcLast,
    Clast,
}

impl EndpointMetric {
    pub const ALL: [Self; ENDPOINT_COUNT] = [
        Self::AucLast,
        Self::Cmax,
        Self::Tmax,
        Self::AumcLast,
        Self::Clast,
    ];
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EndpointEvidenceSource {
    /// Deterministic NCA summaries computed from the same observed profile.
    DerivedObservedNca,
    /// A separately supplied summary, for example a population estimate and CI.
    ExternalSummary,
    /// Clean synthetic truth used only as a training/evaluation target.
    SyntheticTruth,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EndpointConditioningBatch {
    /// Fixed column order given by [`EndpointMetric::ALL`].
    pub median: Array2<f64>,
    pub lower: Array2<f64>,
    pub upper: Array2<f64>,
    pub available: Array2<bool>,
    /// Whether lower/upper are an actual interval rather than point placeholders.
    pub interval_available: Array2<bool>,
    /// `None` means that lower/upper are point placeholders, not confidence limits.
    pub interval_probability: Option<f64>,
    pub source: EndpointEvidenceSource,
}

impl EndpointConditioningBatch {
    pub fn validate(&self, profiles: usize) -> Result<(), MlError> {
        let expected = (profiles, ENDPOINT_COUNT);
        if self.median.dim() != expected
            || self.lower.dim() != expected
            || self.upper.dim() != expected
            || self.available.dim() != expected
            || self.interval_available.dim() != expected
        {
            return Err(MlError::InvalidRequest(format!(
                "endpoint conditioning tensors must all have shape {expected:?}"
            )));
        }
        if self.interval_probability.is_some_and(|probability| {
            !probability.is_finite() || !(0.0..1.0).contains(&probability)
        }) {
            return Err(MlError::InvalidRequest(
                "endpoint interval probability must be strictly between zero and one".into(),
            ));
        }
        for profile in 0..profiles {
            for endpoint in 0..ENDPOINT_COUNT {
                if !self.available[[profile, endpoint]] {
                    continue;
                }
                if self.interval_available[[profile, endpoint]]
                    && self.interval_probability.is_none()
                {
                    return Err(MlError::InvalidRequest(
                        "endpoint interval cells require an interval probability".into(),
                    ));
                }
                let median = self.median[[profile, endpoint]];
                let lower = self.lower[[profile, endpoint]];
                let upper = self.upper[[profile, endpoint]];
                if !median.is_finite()
                    || !lower.is_finite()
                    || !upper.is_finite()
                    || lower > median
                    || median > upper
                    || (EndpointMetric::ALL[endpoint] != EndpointMetric::Tmax
                        && (lower <= 0.0 || median <= 0.0 || upper <= 0.0))
                {
                    return Err(MlError::InvalidRequest(format!(
                        "invalid {:?} endpoint interval for profile {profile}",
                        EndpointMetric::ALL[endpoint]
                    )));
                }
            }
        }
        Ok(())
    }

    /// Compute point summaries from the raw observed profile with the production
    /// f64 tensor engine. No confidence interval is invented: lower and upper equal
    /// the point estimate and `interval_probability` is `None`.
    pub fn from_observed_nca(batch: &BatchInput) -> Result<Self, MlError> {
        Self::from_nca(batch, EndpointEvidenceSource::DerivedObservedNca, None)
    }

    /// Construct synthetic endpoint evidence with a symmetric log-scale interval for
    /// positive endpoints. This is used to teach the model how uncertain summaries
    /// constrain, rather than exactly determine, a latent clean profile.
    /// Used by `opnca-ml-research`'s Burn-based training loops (only crate-external
    /// caller, hence `pub` rather than `pub(crate)`); not called from `opnca-ml` itself.
    pub fn from_synthetic_observed(
        batch: &BatchInput,
        log_half_width: f64,
        interval_probability: f64,
    ) -> Result<Self, MlError> {
        if !log_half_width.is_finite() || log_half_width <= 0.0 {
            return Err(MlError::InvalidRequest(
                "synthetic endpoint log half-width must be positive".into(),
            ));
        }
        Self::from_nca(
            batch,
            EndpointEvidenceSource::DerivedObservedNca,
            Some((log_half_width, interval_probability)),
        )
    }

    /// Used by `opnca-ml-research`'s Burn-based training loops; see note above.
    pub fn from_synthetic_truth(batch: &BatchInput) -> Result<Self, MlError> {
        Self::from_nca(batch, EndpointEvidenceSource::SyntheticTruth, None)
    }

    fn from_nca(
        batch: &BatchInput,
        source: EndpointEvidenceSource,
        interval: Option<(f64, f64)>,
    ) -> Result<Self, MlError> {
        let integration = IntegrationPolicy {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        };
        let metrics = TensorEngine::new(NdarrayBackend)
            .compute_exposure_metrics(batch, &integration)
            .map_err(|error| MlError::Readout(error.to_string()))?;
        let profiles = batch.concentration.dim().0;
        let mut median = Array2::zeros((profiles, ENDPOINT_COUNT));
        for profile in 0..profiles {
            median[[profile, 0]] = metrics.auc_last_hybrid[[profile, 0]];
            median[[profile, 1]] = metrics.cmax[[profile, 0]];
            median[[profile, 2]] = metrics.tmax[[profile, 0]];
            median[[profile, 3]] = metrics.aumc_last_hybrid[[profile, 0]];
            median[[profile, 4]] = metrics.clast[[profile, 0]];
        }
        let mut available = Array2::from_elem((profiles, ENDPOINT_COUNT), false);
        for profile in 0..profiles {
            for endpoint in 0..ENDPOINT_COUNT {
                let value = median[[profile, endpoint]];
                available[[profile, endpoint]] = value.is_finite()
                    && if EndpointMetric::ALL[endpoint] == EndpointMetric::Tmax {
                        value >= 0.0
                    } else {
                        value > 0.0
                    };
                if !available[[profile, endpoint]] {
                    median[[profile, endpoint]] = 0.0;
                }
            }
        }
        let mut lower = median.clone();
        let mut upper = median.clone();
        let mut interval_available = Array2::from_elem((profiles, ENDPOINT_COUNT), false);
        if let Some((half_width, _)) = interval {
            for profile in 0..profiles {
                let time_scale = batch
                    .actual_time
                    .row(profile)
                    .iter()
                    .copied()
                    .filter(|value| value.is_finite())
                    .fold(1.0, f64::max);
                for endpoint in 0..ENDPOINT_COUNT {
                    if !available[[profile, endpoint]] {
                        continue;
                    }
                    interval_available[[profile, endpoint]] = true;
                    let value = median[[profile, endpoint]];
                    if EndpointMetric::ALL[endpoint] == EndpointMetric::Tmax {
                        lower[[profile, endpoint]] = (value - half_width * time_scale).max(0.0);
                        upper[[profile, endpoint]] = value + half_width * time_scale;
                    } else {
                        lower[[profile, endpoint]] = value * (-half_width).exp();
                        upper[[profile, endpoint]] = value * half_width.exp();
                    }
                }
            }
        }
        let result = Self {
            median,
            lower,
            upper,
            available,
            interval_available,
            interval_probability: interval.map(|(_, probability)| probability),
            source,
        };
        result.validate(profiles)?;
        Ok(result)
    }

    /// Replace computed point placeholders with externally estimated intervals while
    /// retaining the endpoint values and explicit evidence source.
    pub fn with_intervals(
        mut self,
        lower: Array2<f64>,
        upper: Array2<f64>,
        interval_probability: f64,
        source: EndpointEvidenceSource,
    ) -> Result<Self, MlError> {
        self.lower = lower;
        self.upper = upper;
        self.interval_probability = Some(interval_probability);
        self.source = source;
        self.interval_available = self.available.clone();
        self.validate(self.median.dim().0)?;
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use ndarray::{array, Array2};
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;

    #[test]
    fn observed_endpoint_tensor_is_explicitly_point_only() {
        let batch = BatchInput {
            concentration: array![[0.0, 4.0, 2.0, 1.0]],
            actual_time: array![[0.0, 1.0, 2.0, 4.0]],
            nominal_time: None,
            structural: Array2::from_elem((1, 4), false),
            observed: Array2::from_elem((1, 4), true),
            blq: Array2::from_elem((1, 4), false),
            missing: Array2::from_elem((1, 4), false),
            excluded: Array2::from_elem((1, 4), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("p".into())],
                dose: array![[100.0]],
                route: vec![Route::Extravascular],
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
        };
        let endpoints = EndpointConditioningBatch::from_observed_nca(&batch).unwrap();
        assert_eq!(endpoints.interval_probability, None);
        assert_eq!(endpoints.median[[0, 1]], 4.0);
        assert_eq!(endpoints.median[[0, 2]], 1.0);
        assert_eq!(endpoints.lower, endpoints.median);
        assert_eq!(endpoints.upper, endpoints.median);
    }
}
