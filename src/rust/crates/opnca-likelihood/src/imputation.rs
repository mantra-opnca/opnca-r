//! Counter-addressed multiple imputation with retained sensitivity and replicate axes.
//!
//! The public tile builder represents the logical `[profile, sensitivity, replicate,
//! time]` tensor as one expanded `[lane, time]` batch at the existing engine boundary.
//! `lane = ((sensitivity * tile_replicates + replicate) * profiles + profile)`, so a
//! downstream production engine evaluates every profile/scenario/replicate in one
//! batch call. Replicate tiling limits live memory without changing any random draw:
//! draws are indexed by the absolute replicate rather than consumed from a mutable RNG.

use std::ops::Range;

use ndarray::Array2;
use opnca_types::{BatchInput, BatchMetadata, ProfileId, UrineCollectionData};

use crate::{
    active_blq, fit_occasion_censored, normal_log_cdf, validate_batch_shapes,
    BoundedOptimizerConfig, LikelihoodError, OccasionCensoredFitBatch,
};

/// Occasion-lognormal imputation controls (spec §8.8-§8.9).
#[derive(Debug, Clone, PartialEq)]
pub struct MultipleImputationConfig {
    pub replicates: usize,
    pub seed: u64,
    pub replicate_tile_size: usize,
    /// Log-concentration shifts for genuinely missing cells. The same counter-based
    /// standard-normal draw is reused across shifts (common random numbers), making
    /// the sensitivity contrast deterministic and less noisy.
    pub sensitivity_shifts: Vec<f64>,
    pub optimizer: BoundedOptimizerConfig,
}

impl Default for MultipleImputationConfig {
    fn default() -> Self {
        Self {
            replicates: 50,
            seed: 20_260_824,
            replicate_tile_size: 8,
            sensitivity_shifts: vec![0.0],
            optimizer: BoundedOptimizerConfig::default(),
        }
    }
}

impl MultipleImputationConfig {
    pub fn validate(&self) -> Result<(), LikelihoodError> {
        if self.replicates < 2 {
            return Err(LikelihoodError::InvalidImputationConfig(
                "at least two replicates are required to estimate between-imputation dispersion",
            ));
        }
        if self.replicate_tile_size == 0 {
            return Err(LikelihoodError::InvalidImputationConfig(
                "replicate tile size must be positive",
            ));
        }
        if self.sensitivity_shifts.is_empty()
            || self
                .sensitivity_shifts
                .iter()
                .any(|shift| !shift.is_finite())
        {
            return Err(LikelihoodError::InvalidImputationConfig(
                "at least one finite sensitivity shift is required",
            ));
        }
        Ok(())
    }
}

/// Fitted common-occasion model and the occasions which must support imputation.
#[derive(Debug, Clone)]
pub struct ImputationModelBatch {
    pub fit: OccasionCensoredFitBatch,
    pub required_occasion: Vec<bool>,
    pub missing_cells: usize,
    pub blq_cells: usize,
}

/// One retained replicate tile, flattened only for the current 2-D engine contract.
#[derive(Debug, Clone)]
pub struct ImputationTile {
    pub batch: BatchInput,
    pub replicate_start: usize,
    pub replicate_count: usize,
    pub sensitivity_count: usize,
    pub original_profiles: usize,
}

impl ImputationTile {
    pub fn lane(&self, profile: usize, sensitivity: usize, local_replicate: usize) -> usize {
        ((sensitivity * self.replicate_count + local_replicate) * self.original_profiles) + profile
    }
}

/// Fit one censored normal distribution per common nominal occasion as a single
/// profile-axis reduction and reject any occasion needed for imputation that is not
/// supported by at least two quantifiable observations and a converged finite fit.
pub fn fit_occasion_imputation_model(
    batch: &BatchInput,
    config: &MultipleImputationConfig,
) -> Result<ImputationModelBatch, LikelihoodError> {
    config.validate()?;
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let nominal = batch
        .nominal_time
        .as_ref()
        .ok_or(LikelihoodError::MissingNominalTime)?;
    if nominal.dim() != (n_profiles, n_time) {
        return Err(LikelihoodError::ShapeMismatch {
            name: "nominal_time",
            expected: (n_profiles, n_time),
            got: nominal.dim(),
        });
    }

    let mut required_occasion = vec![false; n_time];
    let mut missing_cells = 0;
    let mut blq_cells = 0;
    for time in 0..n_time {
        let mut expected_label = None;
        for profile in 0..n_profiles {
            if batch.structural[[profile, time]] || batch.excluded[[profile, time]] {
                continue;
            }
            let label = nominal[[profile, time]];
            if !label.is_finite()
                || expected_label
                    .map(|expected| expected != label)
                    .unwrap_or(false)
            {
                return Err(LikelihoodError::MisalignedNominalOccasion { time });
            }
            expected_label = Some(label);
            if batch.missing[[profile, time]] {
                required_occasion[time] = true;
                missing_cells += 1;
            } else if active_blq(batch, profile, time) {
                required_occasion[time] = true;
                blq_cells += 1;
            }
        }
    }
    if missing_cells + blq_cells == 0 {
        return Err(LikelihoodError::InvalidImputationConfig(
            "the batch has no eligible missing or BLQ cells to impute",
        ));
    }

    let fit = fit_occasion_censored(batch, &config.optimizer)?;
    for (time, &required) in required_occasion.iter().enumerate() {
        if !required {
            continue;
        }
        if !fit.likelihood.structurally_identifiable[[0, time]] {
            return Err(LikelihoodError::ImputationModelUnavailable {
                time,
                reason: "fewer than two quantifiable observations",
            });
        }
        if !fit.diagnostics.converged[[0, time]]
            || !fit.diagnostics.finite[[0, time]]
            || fit.diagnostics.separation[[0, time]]
        {
            return Err(LikelihoodError::ImputationModelUnavailable {
                time,
                reason:
                    "the bounded occasion fit did not converge to a finite non-separated solution",
            });
        }
    }

    Ok(ImputationModelBatch {
        fit,
        required_occasion,
        missing_cells,
        blq_cells,
    })
}

fn splitmix64(mut value: u64) -> u64 {
    value = value.wrapping_add(0x9e37_79b9_7f4a_7c15);
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn indexed_bits(seed: u64, profile: usize, time: usize, replicate: usize, stream: u64) -> u64 {
    let mut value = seed ^ 0xd1b5_4a32_d192_ed03;
    for coordinate in [profile as u64, time as u64, replicate as u64, stream] {
        value = splitmix64(value ^ coordinate.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    }
    value
}

fn uniform_open(seed: u64, profile: usize, time: usize, replicate: usize, stream: u64) -> f64 {
    // Midpoints of the 2^53 equiprobable bins: strictly inside (0, 1).
    let mantissa = indexed_bits(seed, profile, time, replicate, stream) >> 11;
    (mantissa as f64 + 0.5) * (1.0 / 9_007_199_254_740_992.0)
}

fn standard_normal(seed: u64, profile: usize, time: usize, replicate: usize) -> f64 {
    let u1 = uniform_open(seed, profile, time, replicate, 0);
    let u2 = uniform_open(seed, profile, time, replicate, 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn quantile_from_log_cdf(log_probability: f64, upper_bound: f64) -> f64 {
    // Monotone inversion in log space avoids underflow for a far-left truncation.
    let mut lower = upper_bound.min(-1.0) - 1.0;
    while normal_log_cdf(lower) > log_probability && lower > -1.0e6 {
        lower *= 2.0;
    }
    let mut upper = upper_bound;
    for _ in 0..90 {
        let midpoint = lower + 0.5 * (upper - lower);
        if normal_log_cdf(midpoint) < log_probability {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    lower + 0.5 * (upper - lower)
}

fn truncated_upper_standard_normal(
    seed: u64,
    profile: usize,
    time: usize,
    replicate: usize,
    upper: f64,
) -> f64 {
    let log_probability =
        uniform_open(seed, profile, time, replicate, 2).ln() + normal_log_cdf(upper);
    quantile_from_log_cdf(log_probability, upper).min(upper)
}

fn repeat_rows<T: Clone>(source: &Array2<T>, lane_profiles: &[usize]) -> Array2<T> {
    let columns = source.dim().1;
    Array2::from_shape_fn((lane_profiles.len(), columns), |(lane, column)| {
        source[[lane_profiles[lane], column]].clone()
    })
}

fn repeat_metadata(
    metadata: &BatchMetadata,
    lane_profiles: &[usize],
    replicate_start: usize,
    replicate_count: usize,
    original_profiles: usize,
) -> BatchMetadata {
    let profile_ids = lane_profiles
        .iter()
        .enumerate()
        .map(|(lane, &profile)| {
            let block = lane / original_profiles;
            let local_replicate = block % replicate_count;
            let sensitivity = block / replicate_count;
            ProfileId(format!(
                "{}#delta{}#imp{}",
                metadata.profile_ids[profile].0,
                sensitivity,
                replicate_start + local_replicate
            ))
        })
        .collect();
    let urine = metadata.urine.as_ref().map(|urine| UrineCollectionData {
        concentration: repeat_rows(&urine.concentration, lane_profiles),
        volume: repeat_rows(&urine.volume, lane_profiles),
        volume_known: repeat_rows(&urine.volume_known, lane_profiles),
        interval_complete: repeat_rows(&urine.interval_complete, lane_profiles),
    });
    let first_dose_profile_index = metadata.first_dose_profile_index.as_ref().map(|mapping| {
        lane_profiles
            .iter()
            .enumerate()
            .map(|(lane, &profile)| {
                mapping[profile].map(|joined_profile| {
                    let block = lane / original_profiles;
                    block * original_profiles + joined_profile
                })
            })
            .collect()
    });
    BatchMetadata {
        profile_ids,
        dose: repeat_rows(&metadata.dose, lane_profiles),
        route: lane_profiles
            .iter()
            .map(|&profile| metadata.route[profile])
            .collect(),
        infusion_duration: metadata
            .infusion_duration
            .as_ref()
            .map(|value| repeat_rows(value, lane_profiles)),
        interval_bounds: metadata
            .interval_bounds
            .as_ref()
            .map(|value| repeat_rows(value, lane_profiles)),
        urine,
        first_dose_profile_index,
        units: metadata.units.clone(),
    }
}

/// Build a bounded-width tile of completed datasets. Only genuinely missing and active
/// BLQ cells are changed; observed values are bit-for-bit preserved. BLQ draws are
/// upper-truncated at their own LLOQ. The MNAR shift applies only to missing cells.
pub fn build_imputation_tile(
    batch: &BatchInput,
    model: &ImputationModelBatch,
    config: &MultipleImputationConfig,
    replicate_range: Range<usize>,
) -> Result<ImputationTile, LikelihoodError> {
    config.validate()?;
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    if replicate_range.start >= replicate_range.end || replicate_range.end > config.replicates {
        return Err(LikelihoodError::InvalidImputationConfig(
            "replicate tile range must be nonempty and within the configured replicate count",
        ));
    }
    if replicate_range.len() > config.replicate_tile_size {
        return Err(LikelihoodError::InvalidImputationConfig(
            "replicate tile range exceeds the configured tile size",
        ));
    }

    let replicate_count = replicate_range.len();
    let sensitivity_count = config.sensitivity_shifts.len();
    let lane_count = n_profiles * replicate_count * sensitivity_count;
    let lane_profiles: Vec<usize> = (0..lane_count).map(|lane| lane % n_profiles).collect();
    let mut concentration = Array2::zeros((lane_count, n_time));
    let mut structural = repeat_rows(&batch.structural, &lane_profiles);
    let mut observed = repeat_rows(&batch.observed, &lane_profiles);
    let mut blq = repeat_rows(&batch.blq, &lane_profiles);
    let mut missing = repeat_rows(&batch.missing, &lane_profiles);
    let excluded = repeat_rows(&batch.excluded, &lane_profiles);

    for sensitivity in 0..sensitivity_count {
        let shift = config.sensitivity_shifts[sensitivity];
        for local_replicate in 0..replicate_count {
            let absolute_replicate = replicate_range.start + local_replicate;
            for profile in 0..n_profiles {
                let lane =
                    ((sensitivity * replicate_count + local_replicate) * n_profiles) + profile;
                for time in 0..n_time {
                    let is_structural = batch.structural[[profile, time]];
                    let is_excluded = batch.excluded[[profile, time]];
                    let is_missing =
                        batch.missing[[profile, time]] && !is_structural && !is_excluded;
                    let is_blq = active_blq(batch, profile, time);
                    let value = if is_missing || is_blq {
                        let mean = model.fit.parameters.mean[[0, time]];
                        let sigma = model.fit.parameters.sigma[[0, time]];
                        let (z, censoring_limit) = if is_blq {
                            let limit = batch.lloq.as_ref().ok_or(LikelihoodError::MissingLloq)?
                                [[profile, time]];
                            if !limit.is_finite() || limit <= 0.0 {
                                return Err(LikelihoodError::InvalidCell {
                                    field: "LLOQ",
                                    profile,
                                    time,
                                });
                            }
                            let upper = (limit.ln() - mean) / sigma;
                            (
                                truncated_upper_standard_normal(
                                    config.seed,
                                    profile,
                                    time,
                                    absolute_replicate,
                                    upper,
                                ),
                                Some(limit),
                            )
                        } else {
                            (
                                standard_normal(config.seed, profile, time, absolute_replicate),
                                None,
                            )
                        };
                        let log_value = mean + sigma * z + if is_missing { shift } else { 0.0 };
                        let mut imputed = log_value.exp();
                        if let Some(limit) = censoring_limit {
                            // Positive finite IEEE-754 values are ordered by their bit
                            // patterns, so subtracting one gives the strict predecessor.
                            imputed = imputed.min(f64::from_bits(limit.to_bits() - 1));
                        }
                        if !imputed.is_finite() || imputed <= 0.0 {
                            return Err(LikelihoodError::InvalidCell {
                                field: "imputed concentration",
                                profile,
                                time,
                            });
                        }
                        observed[[lane, time]] = true;
                        blq[[lane, time]] = false;
                        missing[[lane, time]] = false;
                        structural[[lane, time]] = false;
                        imputed
                    } else {
                        batch.concentration[[profile, time]]
                    };
                    concentration[[lane, time]] = value;
                }
            }
        }
    }

    Ok(ImputationTile {
        batch: BatchInput {
            concentration,
            actual_time: repeat_rows(&batch.actual_time, &lane_profiles),
            nominal_time: batch
                .nominal_time
                .as_ref()
                .map(|value| repeat_rows(value, &lane_profiles)),
            structural,
            observed,
            blq,
            missing,
            excluded,
            lloq: batch
                .lloq
                .as_ref()
                .map(|value| repeat_rows(value, &lane_profiles)),
            layout: batch.layout,
            metadata: repeat_metadata(
                &batch.metadata,
                &lane_profiles,
                replicate_range.start,
                replicate_count,
                n_profiles,
            ),
        },
        replicate_start: replicate_range.start,
        replicate_count,
        sensitivity_count,
        original_profiles: n_profiles,
    })
}

#[cfg(test)]
mod tests {
    use ndarray::array;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;

    fn batch() -> BatchInput {
        BatchInput {
            concentration: array![
                [10.0, 5.0, 0.0, 0.0],
                [11.0, 4.5, 2.4, 1.2],
                [9.0, 5.5, 2.0, 1.0],
                [10.5, 4.8, 2.2, 0.9]
            ],
            actual_time: Array2::from_shape_fn((4, 4), |(_, t)| t as f64),
            nominal_time: Some(Array2::from_shape_fn((4, 4), |(_, t)| t as f64)),
            structural: Array2::from_elem((4, 4), false),
            observed: array![
                [true, true, false, false],
                [true, true, true, true],
                [true, true, true, true],
                [true, true, true, true]
            ],
            blq: array![
                [false, false, false, true],
                [false, false, false, false],
                [false, false, false, false],
                [false, false, false, false]
            ],
            missing: array![
                [false, false, true, false],
                [false, false, false, false],
                [false, false, false, false],
                [false, false, false, false]
            ],
            excluded: Array2::from_elem((4, 4), false),
            lloq: Some(Array2::from_elem((4, 4), 1.5)),
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: (0..4).map(|i| ProfileId(format!("P{i}"))).collect(),
                dose: Array2::from_elem((4, 1), 100.0),
                route: vec![Route::Extravascular; 4],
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
    fn draws_are_indexed_tile_invariant_and_respect_state_semantics() {
        let batch = batch();
        let config = MultipleImputationConfig {
            replicates: 6,
            replicate_tile_size: 6,
            sensitivity_shifts: vec![-0.5, 0.0, 0.5],
            ..MultipleImputationConfig::default()
        };
        let model = fit_occasion_imputation_model(&batch, &config).unwrap();
        let all = build_imputation_tile(&batch, &model, &config, 0..6).unwrap();
        let small_config = MultipleImputationConfig {
            replicate_tile_size: 2,
            ..config.clone()
        };
        let late = build_imputation_tile(&batch, &model, &small_config, 4..6).unwrap();
        assert_eq!(all.batch.concentration.dim(), (4 * 3 * 6, 4));
        assert_eq!(late.batch.concentration.dim(), (4 * 3 * 2, 4));

        for sensitivity in 0..3 {
            for local in 0..2 {
                let all_lane = all.lane(0, sensitivity, 4 + local);
                let late_lane = late.lane(0, sensitivity, local);
                assert_eq!(
                    all.batch.concentration.row(all_lane),
                    late.batch.concentration.row(late_lane)
                );
            }
        }
        for lane in (0..all.batch.concentration.dim().0).filter(|lane| lane % 4 == 0) {
            assert_eq!(all.batch.concentration[[lane, 0]], 10.0);
            assert_eq!(all.batch.concentration[[lane, 1]], 5.0);
            assert!(all.batch.concentration[[lane, 3]] < 1.5);
            assert!(all.batch.observed[[lane, 2]]);
            assert!(all.batch.observed[[lane, 3]]);
        }
        // Common random numbers make the MNAR log shift an exact multiplicative
        // contrast for genuinely missing cells, while BLQ draws are unchanged.
        let low = all.lane(0, 0, 0);
        let middle = all.lane(0, 1, 0);
        let high = all.lane(0, 2, 0);
        assert!(
            (all.batch.concentration[[high, 2]] / all.batch.concentration[[middle, 2]]
                - 0.5_f64.exp())
            .abs()
                < 1e-12
        );
        assert!(
            (all.batch.concentration[[low, 2]] / all.batch.concentration[[middle, 2]]
                - (-0.5_f64).exp())
            .abs()
                < 1e-12
        );
        assert_eq!(
            all.batch.concentration[[low, 3]],
            all.batch.concentration[[high, 3]]
        );
    }
}
