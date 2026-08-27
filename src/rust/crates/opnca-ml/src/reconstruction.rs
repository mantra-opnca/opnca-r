use std::ops::Range;

use ndarray::{Array2, Array3};
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification, UrineCollectionData,
};
use serde::{Deserialize, Serialize};

use crate::MlError;
use crate::{EndpointConditioningBatch, EndpointEvidenceSource};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QueryGridPolicy {
    /// Each profile's non-structural actual-time cells, preserving their exact times.
    #[default]
    InputGrid,
    /// An explicitly declared, possibly profile-specific grid. Values must remain
    /// within each profile's declared non-structural observation support.
    ExplicitPerProfile { times: Vec<Vec<f64>> },
    /// A common inclusive regular grid, restricted to every profile's declared
    /// observation support. The last value is included when it is within eight
    /// machine epsilons of `end`; otherwise the final point is below `end`.
    Regular { start: f64, end: f64, step: f64 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DoseEvent {
    pub profile: usize,
    pub time: f64,
    pub amount: f64,
    pub route: Route,
    pub infusion_duration: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CovariateBatch {
    pub names: Vec<String>,
    /// `[profile, covariate]`; missing values are arbitrary where `observed` is false.
    pub values: Array2<f64>,
    pub observed: Array2<bool>,
}

#[derive(Debug, Clone)]
pub struct ReconstructionRequest<'a> {
    pub batch: &'a BatchInput,
    pub dose_events: &'a [DoseEvent],
    pub covariates: Option<&'a CovariateBatch>,
    /// Optional NCA summaries derived from the observed data or supplied externally.
    /// Their provenance and interval availability remain explicit in the batch.
    pub endpoint_conditioning: Option<&'a EndpointConditioningBatch>,
    pub query_grid: &'a QueryGridPolicy,
    pub draws: usize,
    pub draw_tile_size: usize,
    pub seed: u64,
}

impl<'a> ReconstructionRequest<'a> {
    pub fn from_batch(
        batch: &'a BatchInput,
        query_grid: &'a QueryGridPolicy,
        draws: usize,
        draw_tile_size: usize,
        seed: u64,
    ) -> Self {
        Self {
            batch,
            dose_events: &[],
            covariates: None,
            endpoint_conditioning: None,
            query_grid,
            draws,
            draw_tile_size,
            seed,
        }
    }

    pub fn with_endpoint_conditioning(
        mut self,
        endpoint_conditioning: &'a EndpointConditioningBatch,
    ) -> Self {
        self.endpoint_conditioning = Some(endpoint_conditioning);
        self
    }

    pub fn validate(&self) -> Result<(), MlError> {
        let shape = self.batch.concentration.dim();
        for (name, got) in [
            ("actual_time", self.batch.actual_time.dim()),
            ("structural", self.batch.structural.dim()),
            ("observed", self.batch.observed.dim()),
            ("blq", self.batch.blq.dim()),
            ("missing", self.batch.missing.dim()),
            ("excluded", self.batch.excluded.dim()),
        ] {
            if got != shape {
                return Err(MlError::InvalidRequest(format!(
                    "{name} shape {got:?} does not match concentration shape {shape:?}"
                )));
            }
        }
        if self
            .batch
            .lloq
            .as_ref()
            .is_some_and(|values| values.dim() != shape)
        {
            return Err(MlError::InvalidRequest(
                "LLOQ shape does not match concentration shape".into(),
            ));
        }
        for profile in 0..shape.0 {
            for time in 0..shape.1 {
                if self.batch.blq[[profile, time]] && self.batch.missing[[profile, time]] {
                    return Err(MlError::InvalidRequest(format!(
                        "profile {profile} time {time} is simultaneously BLQ and missing"
                    )));
                }
                if !self.batch.structural[[profile, time]]
                    && (!self.batch.actual_time[[profile, time]].is_finite()
                        || !self.batch.concentration[[profile, time]].is_finite())
                {
                    return Err(MlError::InvalidRequest(format!(
                        "profile {profile} time {time} has non-finite active input"
                    )));
                }
                if self.batch.blq[[profile, time]]
                    && self.batch.lloq.as_ref().is_none_or(|values| {
                        !values[[profile, time]].is_finite() || values[[profile, time]] <= 0.0
                    })
                {
                    return Err(MlError::InvalidRequest(format!(
                        "profile {profile} time {time} is BLQ without a positive finite LLOQ"
                    )));
                }
            }
        }
        if self.draws < 2 {
            return Err(MlError::InvalidRequest(
                "at least two coherent profile draws are required".into(),
            ));
        }
        if self.draw_tile_size == 0 {
            return Err(MlError::InvalidRequest(
                "draw tile size must be positive".into(),
            ));
        }
        if self.batch.metadata.profile_ids.len() != shape.0
            || self.batch.metadata.route.len() != shape.0
            || self.batch.metadata.dose.dim() != (shape.0, 1)
        {
            return Err(MlError::InvalidRequest(
                "profile metadata does not match the profile axis".into(),
            ));
        }
        if let Some(covariates) = self.covariates {
            if covariates.values.dim() != covariates.observed.dim()
                || covariates.values.dim().0 != shape.0
                || covariates.values.dim().1 != covariates.names.len()
            {
                return Err(MlError::InvalidRequest(
                    "covariate values, masks, names, and profile axis disagree".into(),
                ));
            }
        }
        if let Some(endpoint_conditioning) = self.endpoint_conditioning {
            endpoint_conditioning.validate(shape.0)?;
        }
        for event in self.dose_events {
            if event.profile >= shape.0
                || !event.time.is_finite()
                || !event.amount.is_finite()
                || event.amount <= 0.0
                || event
                    .infusion_duration
                    .is_some_and(|duration| !duration.is_finite() || duration < 0.0)
            {
                return Err(MlError::InvalidRequest(
                    "dose events require valid profile indices, finite times, positive amounts, and nonnegative infusion durations".into(),
                ));
            }
        }
        let _ = resolve_query_grid(self.batch, self.query_grid)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct DrawLayout {
    pub original_profiles: usize,
    pub draw_start: usize,
    pub draw_count: usize,
}

impl DrawLayout {
    pub fn lane(&self, profile: usize, local_draw: usize) -> usize {
        local_draw * self.original_profiles + profile
    }

    pub fn absolute_draw(&self, local_draw: usize) -> usize {
        self.draw_start + local_draw
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ReconstructionDiagnostics {
    pub context_points: usize,
    pub quantifiable_points: usize,
    pub blq_points: usize,
    pub missing_points: usize,
    pub posterior_latent_sd: Option<f64>,
    pub out_of_domain_score: Option<f64>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ReconstructionProvenance {
    pub model_name: String,
    pub model_version: String,
    pub checkpoint_sha256: String,
    pub config_sha256: String,
    pub burn_version: Option<String>,
    pub backend: String,
    pub inference_precision: String,
    pub nca_precision: String,
    pub seed: u64,
    pub draws_requested: usize,
    pub draw_tile_size: usize,
    pub query_grid: QueryGridPolicy,
    pub query_grid_sha256: String,
    pub training_manifest_sha256: String,
    pub endpoint_conditioning: Option<EndpointConditioningProvenance>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EndpointConditioningProvenance {
    pub source: EndpointEvidenceSource,
    pub interval_probability: Option<f64>,
    pub tensor_sha256: String,
}

#[derive(Debug, Clone)]
pub struct ReconstructionTile {
    /// Completed clean profiles, flattened as `[draw * profile, time]`.
    pub batch: BatchInput,
    pub layout: DrawLayout,
    pub query_lengths: Vec<usize>,
    pub diagnostics: Vec<ReconstructionDiagnostics>,
    /// Optional draw-level assessment of how strongly each query point should
    /// influence the reconstructed curve. Rows use the same flattened lane order as
    /// `batch`; padded query cells are `NaN`.
    pub point_diagnostics: Option<PointReliabilityDiagnostics>,
}

#[derive(Debug, Clone)]
pub struct PointReliabilityDiagnostics {
    pub observation_log_sd: Array2<f64>,
    pub contamination_probability: Array2<f64>,
    pub reliability_weight: Array2<f64>,
    /// Observed minus reconstructed concentration on the log scale. This is `NaN`
    /// for queries that do not coincide with a quantifiable input observation.
    pub log_residual: Array2<f64>,
}

pub trait ProfileReconstructor {
    type Error: std::fmt::Display;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error>;

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error>;
}

pub fn resolve_query_grid(
    batch: &BatchInput,
    policy: &QueryGridPolicy,
) -> Result<Vec<Vec<f64>>, MlError> {
    let profiles = batch.concentration.dim().0;
    let mut grids = match policy {
        QueryGridPolicy::InputGrid => (0..profiles)
            .map(|profile| {
                let mut times = (0..batch.concentration.dim().1)
                    .filter(|&time| !batch.structural[[profile, time]])
                    .map(|time| batch.actual_time[[profile, time]])
                    .collect::<Vec<_>>();
                times.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
                times
            })
            .collect(),
        QueryGridPolicy::ExplicitPerProfile { times } => {
            if times.len() != profiles {
                return Err(MlError::InvalidRequest(format!(
                    "explicit query grids have {} profiles; expected {profiles}",
                    times.len()
                )));
            }
            times.clone()
        }
        QueryGridPolicy::Regular { start, end, step } => {
            if !start.is_finite()
                || !end.is_finite()
                || !step.is_finite()
                || *step <= 0.0
                || end < start
            {
                return Err(MlError::InvalidRequest(
                    "regular grid requires finite start/end, end >= start, and positive step"
                        .into(),
                ));
            }
            let count = (((end - start) / step) + 8.0 * f64::EPSILON).floor() as usize + 1;
            let common = (0..count)
                .map(|index| start + index as f64 * step)
                .collect::<Vec<_>>();
            vec![common; profiles]
        }
    };

    for (profile, grid) in grids.iter_mut().enumerate() {
        if grid.is_empty() {
            return Err(MlError::InvalidRequest(format!(
                "profile {profile} has an empty query grid"
            )));
        }
        if grid.iter().any(|time| !time.is_finite())
            || grid.windows(2).any(|pair| pair[1] <= pair[0])
        {
            return Err(MlError::InvalidRequest(format!(
                "profile {profile} query times must be finite and strictly increasing"
            )));
        }
        let support = (0..batch.concentration.dim().1)
            .filter(|&time| !batch.structural[[profile, time]])
            .map(|time| batch.actual_time[[profile, time]])
            .fold(None, |bounds, time| match bounds {
                None => Some((time, time)),
                Some((lower, upper)) => Some((lower.min(time), upper.max(time))),
            })
            .ok_or_else(|| {
                MlError::InvalidRequest(format!(
                    "profile {profile} has no declared observation support"
                ))
            })?;
        let tolerance = 8.0 * f64::EPSILON * support.0.abs().max(support.1.abs()).max(1.0);
        if grid
            .iter()
            .any(|&time| time < support.0 - tolerance || time > support.1 + tolerance)
        {
            return Err(MlError::InvalidRequest(format!(
                "profile {profile} query grid leaves observed support [{}, {}]",
                support.0, support.1
            )));
        }
    }
    Ok(grids)
}

/// Convert coherent clean-profile draws to the exact 2-D `BatchInput` boundary.
/// `concentration` has shape `[local_draw, profile, padded_query_time]`.
pub fn completed_tile_from_draws(
    source: &BatchInput,
    query_grid: &[Vec<f64>],
    concentration: Array3<f64>,
    draw_start: usize,
    diagnostics: Vec<ReconstructionDiagnostics>,
) -> Result<ReconstructionTile, MlError> {
    let (draw_count, profiles, max_time) = concentration.dim();
    if profiles != source.concentration.dim().0
        || query_grid.len() != profiles
        || query_grid.iter().any(|grid| grid.len() > max_time)
        || diagnostics.len() != profiles
    {
        return Err(MlError::InvalidRequest(
            "draw tensor, query grids, diagnostics, and source profile axis disagree".into(),
        ));
    }
    let lanes = draw_count * profiles;
    let mut values = Array2::zeros((lanes, max_time));
    let mut times = Array2::zeros((lanes, max_time));
    let mut structural = Array2::from_elem((lanes, max_time), true);
    let mut observed = Array2::from_elem((lanes, max_time), false);
    for draw in 0..draw_count {
        for profile in 0..profiles {
            let lane = draw * profiles + profile;
            for (time, &actual_time) in query_grid[profile].iter().enumerate() {
                let value = concentration[[draw, profile, time]];
                if !value.is_finite() || value < 0.0 {
                    return Err(MlError::Reconstruction(format!(
                        "draw {} profile {profile} query {time} produced invalid concentration {value}",
                        draw_start + draw
                    )));
                }
                values[[lane, time]] = value;
                times[[lane, time]] = actual_time;
                structural[[lane, time]] = false;
                observed[[lane, time]] = true;
            }
        }
    }
    let batch = BatchInput {
        concentration: values,
        actual_time: times.clone(),
        nominal_time: Some(times),
        structural,
        observed,
        blq: Array2::from_elem((lanes, max_time), false),
        missing: Array2::from_elem((lanes, max_time), false),
        excluded: Array2::from_elem((lanes, max_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: repeat_metadata(&source.metadata, draw_count)?,
    };
    Ok(ReconstructionTile {
        batch,
        layout: DrawLayout {
            original_profiles: profiles,
            draw_start,
            draw_count,
        },
        query_lengths: query_grid.iter().map(Vec::len).collect(),
        diagnostics,
        point_diagnostics: None,
    })
}

fn repeat_rows(values: &Array2<f64>, draws: usize) -> Array2<f64> {
    let (profiles, columns) = values.dim();
    Array2::from_shape_fn((profiles * draws, columns), |(lane, column)| {
        values[[lane % profiles, column]]
    })
}

fn repeat_bools(values: &Array2<bool>, draws: usize) -> Array2<bool> {
    let (profiles, columns) = values.dim();
    Array2::from_shape_fn((profiles * draws, columns), |(lane, column)| {
        values[[lane % profiles, column]]
    })
}

fn repeat_metadata(source: &BatchMetadata, draws: usize) -> Result<BatchMetadata, MlError> {
    let profiles = source.profile_ids.len();
    if source.dose.dim() != (profiles, 1) || source.route.len() != profiles {
        return Err(MlError::InvalidRequest(
            "source metadata shape does not match profile IDs".into(),
        ));
    }
    let mut profile_ids = Vec::with_capacity(profiles * draws);
    let mut route = Vec::with_capacity(profiles * draws);
    for draw in 0..draws {
        for profile in 0..profiles {
            profile_ids.push(ProfileId(format!(
                "{}#draw={draw}",
                source.profile_ids[profile].0
            )));
            route.push(source.route[profile]);
        }
    }
    let first_dose_profile_index = source.first_dose_profile_index.as_ref().map(|indices| {
        (0..draws)
            .flat_map(|draw| {
                indices
                    .iter()
                    .map(move |index| index.map(|value| draw * profiles + value))
            })
            .collect()
    });
    let urine = source.urine.as_ref().map(|urine| UrineCollectionData {
        concentration: repeat_rows(&urine.concentration, draws),
        volume: repeat_rows(&urine.volume, draws),
        volume_known: repeat_bools(&urine.volume_known, draws),
        interval_complete: repeat_bools(&urine.interval_complete, draws),
    });
    Ok(BatchMetadata {
        profile_ids,
        dose: repeat_rows(&source.dose, draws),
        route,
        infusion_duration: source
            .infusion_duration
            .as_ref()
            .map(|values| repeat_rows(values, draws)),
        interval_bounds: source
            .interval_bounds
            .as_ref()
            .map(|values| repeat_rows(values, draws)),
        urine,
        first_dose_profile_index,
        units: UnitSpecification {
            concentration: source.units.concentration.clone(),
            time: source.units.time.clone(),
            dose: source.units.dose.clone(),
        },
    })
}

#[cfg(test)]
mod tests {
    use ndarray::{array, Array3};
    use opnca_types::{BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;

    fn batch() -> BatchInput {
        BatchInput {
            concentration: array![[10.0, 5.0], [8.0, 4.0]],
            actual_time: array![[0.0, 1.0], [0.0, 2.0]],
            nominal_time: None,
            structural: Array2::from_elem((2, 2), false),
            observed: Array2::from_elem((2, 2), true),
            blq: Array2::from_elem((2, 2), false),
            missing: Array2::from_elem((2, 2), false),
            excluded: Array2::from_elem((2, 2), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("a".into()), ProfileId("b".into())],
                dose: array![[10.0], [20.0]],
                route: vec![Route::IntravenousBolus, Route::Extravascular],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: Some(vec![None, Some(0)]),
                units: UnitSpecification {
                    concentration: "mg/L".into(),
                    time: "h".into(),
                    dose: "mg".into(),
                },
            },
        }
    }

    #[test]
    fn completed_draw_tile_has_reversible_lane_order_and_repeated_joins() {
        let source = batch();
        let grids = resolve_query_grid(&source, &QueryGridPolicy::InputGrid).unwrap();
        let draws =
            Array3::from_shape_vec((2, 2, 2), vec![10.0, 5.0, 8.0, 4.0, 11.0, 6.0, 9.0, 5.0])
                .unwrap();
        let tile = completed_tile_from_draws(
            &source,
            &grids,
            draws,
            4,
            vec![ReconstructionDiagnostics::default(); 2],
        )
        .unwrap();
        assert_eq!(tile.layout.lane(1, 1), 3);
        assert_eq!(tile.layout.absolute_draw(1), 5);
        assert_eq!(tile.batch.concentration.row(3).to_vec(), vec![9.0, 5.0]);
        assert_eq!(
            tile.batch.metadata.first_dose_profile_index,
            Some(vec![None, Some(0), None, Some(2)])
        );
    }

    #[test]
    fn declared_grids_reject_nonincreasing_times() {
        let result = resolve_query_grid(
            &batch(),
            &QueryGridPolicy::ExplicitPerProfile {
                times: vec![vec![0.0, 1.0], vec![0.0, 0.0]],
            },
        );
        assert!(matches!(result, Err(MlError::InvalidRequest(_))));
    }

    #[test]
    fn declared_grids_reject_extrapolation() {
        let result = resolve_query_grid(
            &batch(),
            &QueryGridPolicy::ExplicitPerProfile {
                times: vec![vec![0.0, 1.1], vec![0.0, 2.0]],
            },
        );
        assert!(matches!(result, Err(MlError::InvalidRequest(_))));
    }
}
