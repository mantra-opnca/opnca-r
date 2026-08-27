//! Presentation boundary for robust, within-support profile reconstruction.

use opnca_types::{Estimand, ProfileId, QualityFlag};
use serde::{Deserialize, Serialize};

use crate::reconstruction::{
    resolve_query_grid, ProfileReconstructor, ReconstructionProvenance, ReconstructionRequest,
};
use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CleanCurveConfig {
    pub draws: usize,
    pub draw_tile_size: usize,
    pub seed: u64,
    /// Central interval probability across coherent clean-profile draws.
    pub interval_probability: f64,
}

impl Default for CleanCurveConfig {
    fn default() -> Self {
        Self {
            draws: 50,
            draw_tile_size: 8,
            seed: 20_260_825,
            interval_probability: 0.90,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CleanCurvePoint {
    /// Source-cell index when the query exactly coincides with an input time.
    pub input_index: Option<usize>,
    pub actual_time: f64,
    pub observed_concentration: Option<f64>,
    pub clean_median: f64,
    pub clean_lower: f64,
    pub clean_upper: f64,
    pub contamination_probability: Option<f64>,
    pub reliability_weight: Option<f64>,
    pub log_residual: Option<f64>,
    pub blq: bool,
    pub missing: bool,
    pub excluded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CleanProfileCurve {
    pub profile_id: ProfileId,
    pub estimand: Estimand,
    pub quality_flags: Vec<QualityFlag>,
    pub support_start: f64,
    pub support_end: f64,
    pub out_of_domain_score: Option<f64>,
    /// False when model diagnostics indicate that the curve should remain review-only.
    pub recommended_for_use: bool,
    pub warnings: Vec<String>,
    pub points: Vec<CleanCurvePoint>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CleanCurveOutput {
    pub curves: Vec<CleanProfileCurve>,
    pub provenance: ReconstructionProvenance,
}

/// Reconstruct a clean curve on the request's within-support query grid. All
/// quantifiable and BLQ points remain model context. Query points that coincide with
/// input cells retain their observed state; intermediate dense-grid points have no
/// `input_index` or observed concentration.
pub fn reconstruct_clean_curves<R: ProfileReconstructor>(
    reconstructor: &R,
    request: &ReconstructionRequest<'_>,
    config: &CleanCurveConfig,
) -> Result<CleanCurveOutput, MlError> {
    request.validate()?;
    if config.draws != request.draws
        || config.draw_tile_size != request.draw_tile_size
        || config.seed != request.seed
        || !(0.0..1.0).contains(&config.interval_probability)
    {
        return Err(MlError::InvalidRequest(
            "clean-curve config must match request draws/tile/seed and use an interval probability in (0, 1)"
                .into(),
        ));
    }

    let profiles = request.batch.concentration.dim().0;
    let query_grid = resolve_query_grid(request.batch, request.query_grid)?;
    let source_indices = query_grid
        .iter()
        .enumerate()
        .map(|(profile, grid)| {
            grid.iter()
                .map(|&query_time| {
                    (0..request.batch.concentration.dim().1).find(|&time| {
                        !request.batch.structural[[profile, time]]
                            && request.batch.actual_time[[profile, time]] == query_time
                    })
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let mut clean_draws = query_grid
        .iter()
        .map(|grid| vec![Vec::<f64>::with_capacity(config.draws); grid.len()])
        .collect::<Vec<_>>();
    let mut contamination = query_grid
        .iter()
        .map(|grid| vec![Vec::<f64>::with_capacity(config.draws); grid.len()])
        .collect::<Vec<_>>();
    let mut profile_diagnostics = None;
    let mut start = 0;
    while start < request.draws {
        let end = (start + request.draw_tile_size).min(request.draws);
        let tile = reconstructor
            .reconstruct_tile(request, start..end)
            .map_err(|error| MlError::Reconstruction(error.to_string()))?;
        if profile_diagnostics.is_none() {
            profile_diagnostics = Some(tile.diagnostics.clone());
        }
        for local_draw in 0..tile.layout.draw_count {
            for profile in 0..profiles {
                let lane = tile.layout.lane(profile, local_draw);
                for query in 0..query_grid[profile].len() {
                    clean_draws[profile][query].push(tile.batch.concentration[[lane, query]]);
                    if let Some(diagnostics) = &tile.point_diagnostics {
                        let value = diagnostics.contamination_probability[[lane, query]];
                        if value.is_finite() {
                            contamination[profile][query].push(value);
                        }
                    }
                }
            }
        }
        start = end;
    }

    let alpha = (1.0 - config.interval_probability) / 2.0;
    let curves = (0..profiles)
        .map(|profile| {
            let points = source_indices[profile]
                .iter()
                .enumerate()
                .map(|(query, &input_index)| {
                    let values = &mut clean_draws[profile][query];
                    values.sort_by(f64::total_cmp);
                    let clean_median = quantile(values, 0.5).unwrap_or(f64::NAN);
                    let point_contamination = mean(&contamination[profile][query]);
                    let observed = input_index.is_some_and(|input_index| {
                        request.batch.observed[[profile, input_index]]
                            && !request.batch.blq[[profile, input_index]]
                            && !request.batch.missing[[profile, input_index]]
                            && !request.batch.excluded[[profile, input_index]]
                    });
                    let observed_concentration = input_index
                        .filter(|_| observed)
                        .map(|input_index| request.batch.concentration[[profile, input_index]]);
                    CleanCurvePoint {
                        input_index,
                        actual_time: query_grid[profile][query],
                        observed_concentration,
                        clean_median,
                        clean_lower: quantile(values, alpha).unwrap_or(f64::NAN),
                        clean_upper: quantile(values, 1.0 - alpha).unwrap_or(f64::NAN),
                        contamination_probability: point_contamination,
                        reliability_weight: point_contamination.map(|value| 1.0 - value),
                        log_residual: observed_concentration
                            .map(|value| value.max(1e-12).ln() - clean_median.max(1e-12).ln()),
                        blq: input_index
                            .is_some_and(|input_index| request.batch.blq[[profile, input_index]]),
                        missing: input_index.is_some_and(|input_index| {
                            request.batch.missing[[profile, input_index]]
                        }),
                        excluded: input_index.is_some_and(|input_index| {
                            request.batch.excluded[[profile, input_index]]
                        }),
                    }
                })
                .collect::<Vec<_>>();
            let out_of_domain_score = profile_diagnostics
                .as_ref()
                .and_then(|diagnostics| diagnostics[profile].out_of_domain_score);
            CleanProfileCurve {
                profile_id: request.batch.metadata.profile_ids[profile].clone(),
                estimand: Estimand::ModelAssisted,
                quality_flags: vec![QualityFlag::ModelAssistedEstimate],
                support_start: points.first().map_or(f64::NAN, |point| point.actual_time),
                support_end: points.last().map_or(f64::NAN, |point| point.actual_time),
                out_of_domain_score,
                recommended_for_use: out_of_domain_score.is_none_or(|score| score < 1.0),
                warnings: profile_diagnostics
                    .as_ref()
                    .map_or_else(Vec::new, |diagnostics| {
                        diagnostics[profile].warnings.clone()
                    }),
                points,
            }
        })
        .collect();
    let provenance = reconstructor
        .provenance(request)
        .map_err(|error| MlError::Reconstruction(error.to_string()))?;
    Ok(CleanCurveOutput { curves, provenance })
}

fn mean(values: &[f64]) -> Option<f64> {
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

fn quantile(sorted: &[f64], probability: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let position = probability.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    Some(sorted[lower] * (1.0 - fraction) + sorted[upper] * fraction)
}
