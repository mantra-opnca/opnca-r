//! Posterior-uncertainty sampling-time ranking.
//!
//! This is a transparent heuristic, not an optimal-design claim: candidate times are
//! ranked by posterior variance of clean log concentration under coherent profile
//! draws. Existing quantifiable context times are excluded.

use ndarray::Array3;
use serde::{Deserialize, Serialize};

use crate::reconstruction::{resolve_query_grid, ProfileReconstructor, ReconstructionRequest};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct SamplingRecommendation {
    pub profile: usize,
    pub time: f64,
    pub log_concentration_variance: f64,
    pub rank: usize,
}

pub fn rank_sampling_times<R>(
    reconstructor: &R,
    request: &ReconstructionRequest<'_>,
    top_k_per_profile: usize,
) -> Result<Vec<SamplingRecommendation>, MlError>
where
    R: ProfileReconstructor,
{
    request.validate()?;
    if top_k_per_profile == 0 {
        return Ok(Vec::new());
    }
    let grids = resolve_query_grid(request.batch, request.query_grid)?;
    let profiles = request.batch.concentration.dim().0;
    let max_time = grids.iter().map(Vec::len).max().unwrap_or(0);
    let mut values = Array3::<f64>::zeros((request.draws, profiles, max_time));
    for start in (0..request.draws).step_by(request.draw_tile_size) {
        let end = (start + request.draw_tile_size).min(request.draws);
        let tile = reconstructor
            .reconstruct_tile(request, start..end)
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        for local_draw in 0..tile.layout.draw_count {
            for profile in 0..profiles {
                let lane = tile.layout.lane(profile, local_draw);
                for time in 0..grids[profile].len() {
                    values[[start + local_draw, profile, time]] =
                        tile.batch.concentration[[lane, time]];
                }
            }
        }
    }

    let mut recommendations = Vec::new();
    for profile in 0..profiles {
        let mut candidates = Vec::new();
        for (time_index, &time) in grids[profile].iter().enumerate() {
            if is_existing_context_time(request, profile, time) {
                continue;
            }
            let logs = (0..request.draws)
                .filter_map(|draw| {
                    let value = values[[draw, profile, time_index]];
                    (value.is_finite() && value > 0.0).then(|| value.ln())
                })
                .collect::<Vec<_>>();
            if logs.len() < 2 {
                continue;
            }
            let mean = logs.iter().sum::<f64>() / logs.len() as f64;
            let variance = logs.iter().map(|value| (value - mean).powi(2)).sum::<f64>()
                / (logs.len() - 1) as f64;
            candidates.push((time, variance));
        }
        candidates.sort_by(|left, right| {
            right
                .1
                .total_cmp(&left.1)
                .then_with(|| left.0.total_cmp(&right.0))
        });
        for (rank, (time, variance)) in candidates.into_iter().take(top_k_per_profile).enumerate() {
            recommendations.push(SamplingRecommendation {
                profile,
                time,
                log_concentration_variance: variance,
                rank: rank + 1,
            });
        }
    }
    Ok(recommendations)
}

fn is_existing_context_time(
    request: &ReconstructionRequest<'_>,
    profile: usize,
    candidate: f64,
) -> bool {
    (0..request.batch.concentration.dim().1).any(|time| {
        !request.batch.structural[[profile, time]]
            && !request.batch.excluded[[profile, time]]
            && request.batch.observed[[profile, time]]
            && !request.batch.missing[[profile, time]]
            && !request.batch.blq[[profile, time]]
            && (request.batch.actual_time[[profile, time]] - candidate).abs()
                <= f64::EPSILON * candidate.abs().max(1.0) * 8.0
    })
}

#[cfg(test)]
mod tests {
    use std::ops::Range;

    use ndarray::{array, Array2, Array3};
    use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;
    use crate::reconstruction::{
        completed_tile_from_draws, resolve_query_grid, QueryGridPolicy, ReconstructionDiagnostics,
        ReconstructionProvenance, ReconstructionTile,
    };

    struct IncreasingUncertainty;

    impl ProfileReconstructor for IncreasingUncertainty {
        type Error = MlError;

        fn reconstruct_tile(
            &self,
            request: &ReconstructionRequest<'_>,
            range: Range<usize>,
        ) -> Result<ReconstructionTile, Self::Error> {
            let grids = resolve_query_grid(request.batch, request.query_grid)?;
            let draws = Array3::from_shape_fn((range.len(), 1, 3), |(draw, _, time)| {
                (((range.start + draw) as f64 - 1.5) * time as f64 * 0.2).exp()
            });
            completed_tile_from_draws(
                request.batch,
                &grids,
                draws,
                range.start,
                vec![ReconstructionDiagnostics::default()],
            )
        }

        fn provenance(
            &self,
            _request: &ReconstructionRequest<'_>,
        ) -> Result<ReconstructionProvenance, Self::Error> {
            unreachable!("sampling ranking does not request presentation provenance")
        }
    }

    #[test]
    fn ranks_unobserved_time_with_greatest_draw_variance_first() {
        let batch = BatchInput {
            concentration: array![[1.0, 0.0, 0.0]],
            actual_time: array![[0.0, 1.0, 2.0]],
            nominal_time: None,
            structural: Array2::from_elem((1, 3), false),
            observed: array![[true, false, false]],
            blq: Array2::from_elem((1, 3), false),
            missing: array![[false, true, true]],
            excluded: Array2::from_elem((1, 3), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("p".into())],
                dose: array![[1.0]],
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
        };
        let grid = QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &grid, 4, 2, 3);
        let ranked = rank_sampling_times(&IncreasingUncertainty, &request, 2).unwrap();
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].time, 2.0);
        assert_eq!(ranked[1].time, 1.0);
    }
}
