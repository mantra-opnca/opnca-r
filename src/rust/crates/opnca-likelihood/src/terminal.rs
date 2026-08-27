//! OLS-prescreened, candidate-axis-tiled censored terminal regression (spec §7.7).
//!
//! Prescreening is a reverse time scan over every retained profile, retaining only a
//! bounded top-K OLS frontier. Censored fitting then processes that shortlist in
//! candidate tiles. At no point is the complete `[profile, all candidates, time]`
//! tensor materialized. The moment scan is `O(NT)` and bounded top-K insertion is
//! `O(NTK)` if K itself is treated as variable. Exact censored fitting is `O(N K T I)`
//! for I optimizer iterations; tiling changes peak memory, not that arithmetic
//! complexity.

use ndarray::Array2;
use opnca_types::BatchInput;

use crate::optimizer::{fit_local_lanes, BoundedOptimizerConfig};
use crate::{
    active_blq, active_observed, validate_batch_shapes, ConvergenceDiagnosticsBatch,
    LikelihoodError,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LikelihoodCriterion {
    Aic,
    Aicc,
    Bic,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CensoredTerminalConfig {
    pub optimizer: BoundedOptimizerConfig,
    pub shortlist_size: usize,
    pub tile_size: usize,
    pub min_observed: usize,
    pub exclude_tmax: bool,
    pub require_negative_ols_slope: bool,
    pub criterion: LikelihoodCriterion,
}

impl Default for CensoredTerminalConfig {
    fn default() -> Self {
        Self {
            optimizer: BoundedOptimizerConfig::default(),
            shortlist_size: 4,
            tile_size: 2,
            min_observed: 3,
            exclude_tmax: true,
            require_negative_ols_slope: true,
            criterion: LikelihoodCriterion::Bic,
        }
    }
}

impl CensoredTerminalConfig {
    fn validate(&self) -> Result<(), LikelihoodError> {
        if self.shortlist_size == 0 || self.tile_size == 0 {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "terminal shortlist and tile sizes must be positive",
            ));
        }
        if self.min_observed < 3 {
            return Err(LikelihoodError::InvalidOptimizerConfig(
                "OLS terminal prescreening requires at least three observed values",
            ));
        }
        Ok(())
    }
}

/// The bounded OLS shortlist retained for censored fitting. Every array is
/// `[profile, shortlist slot]`; invalid/unfilled slots use `start_index=-1` and NaN
/// floating-point values.
#[derive(Debug, Clone)]
pub struct TerminalPrescreenBatch {
    pub start_index: Array2<i64>,
    pub intercept: Array2<f64>,
    pub slope: Array2<f64>,
    pub adjusted_r2: Array2<f64>,
    pub observed_count: Array2<usize>,
    pub total_count: Array2<usize>,
}

/// Fitted shortlist and likelihood-based selected candidate. Ordinary adjusted R² is
/// retained only as prescreen provenance; `criterion_value` is the final comparison
/// score and lower is better.
#[derive(Debug, Clone)]
pub struct CensoredTerminalFitBatch {
    pub prescreen: TerminalPrescreenBatch,
    pub intercept: Array2<f64>,
    pub slope: Array2<f64>,
    pub sigma: Array2<f64>,
    pub log_likelihood: Array2<f64>,
    pub criterion_value: Array2<f64>,
    pub observed_count: Array2<usize>,
    pub blq_count: Array2<usize>,
    pub diagnostics: ConvergenceDiagnosticsBatch,
    pub selected_slot: Array2<i64>,
    pub selected_start_index: Array2<i64>,
}

fn better_prescreen(
    adjusted_r2: f64,
    observed_count: usize,
    start: usize,
    old_adjusted_r2: f64,
    old_observed_count: usize,
    old_start: i64,
) -> bool {
    old_start < 0
        || adjusted_r2 > old_adjusted_r2
        || (adjusted_r2 == old_adjusted_r2
            && (observed_count > old_observed_count
                || (observed_count == old_observed_count && (start as i64) < old_start)))
}

/// Reverse-scan quantifiable observations and retain a bounded top-K OLS shortlist.
/// BLQ cells contribute to `total_count` but not to the OLS moments.
pub fn prescreen_terminal_candidates(
    batch: &BatchInput,
    config: &CensoredTerminalConfig,
) -> Result<TerminalPrescreenBatch, LikelihoodError> {
    config.validate()?;
    let (n_profiles, n_time) = validate_batch_shapes(batch)?;
    let k = config.shortlist_size;
    let mut start_index = Array2::from_elem((n_profiles, k), -1_i64);
    let mut intercept = Array2::from_elem((n_profiles, k), f64::NAN);
    let mut slope = Array2::from_elem((n_profiles, k), f64::NAN);
    let mut adjusted_r2 = Array2::from_elem((n_profiles, k), f64::NAN);
    let mut observed_count = Array2::zeros((n_profiles, k));
    let mut total_count = Array2::zeros((n_profiles, k));

    let mut tmax_index = vec![-1_i64; n_profiles];
    let mut cmax = vec![f64::NEG_INFINITY; n_profiles];
    for time in 0..n_time {
        for profile in 0..n_profiles {
            if active_observed(batch, profile, time) {
                let concentration = batch.concentration[[profile, time]];
                if !concentration.is_finite() || concentration <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "observed concentration",
                        profile,
                        time,
                    });
                }
                if concentration > cmax[profile] {
                    cmax[profile] = concentration;
                    tmax_index[profile] = time as i64;
                }
            }
        }
    }

    let mut n = vec![0.0; n_profiles];
    let mut total = vec![0_usize; n_profiles];
    let mut mean_t = vec![0.0; n_profiles];
    let mut mean_y = vec![0.0; n_profiles];
    let mut m_tt = vec![0.0; n_profiles];
    let mut m_ty = vec![0.0; n_profiles];
    let mut m_yy = vec![0.0; n_profiles];

    // Time is the reverse scan axis; every step updates the complete profile batch.
    for time in (0..n_time).rev() {
        for profile in 0..n_profiles {
            let is_observed = active_observed(batch, profile, time);
            let is_blq = active_blq(batch, profile, time);
            if is_observed || is_blq {
                total[profile] += 1;
            }
            if is_observed {
                let x = batch.actual_time[[profile, time]];
                let concentration = batch.concentration[[profile, time]];
                if !x.is_finite() || !concentration.is_finite() || concentration <= 0.0 {
                    return Err(LikelihoodError::InvalidCell {
                        field: "OLS prescreen cell",
                        profile,
                        time,
                    });
                }
                let y = concentration.ln();
                let new_n = n[profile] + 1.0;
                let dx = x - mean_t[profile];
                let dy = y - mean_y[profile];
                mean_t[profile] += dx / new_n;
                mean_y[profile] += dy / new_n;
                m_tt[profile] += dx * (x - mean_t[profile]);
                m_ty[profile] += dx * (y - mean_y[profile]);
                m_yy[profile] += dy * (y - mean_y[profile]);
                n[profile] = new_n;
            }
            let post_tmax = !config.exclude_tmax || (time as i64) > tmax_index[profile];
            if !is_observed
                || !post_tmax
                || n[profile] < config.min_observed as f64
                || m_tt[profile] <= 0.0
                || m_yy[profile] <= 0.0
            {
                continue;
            }
            let candidate_slope = m_ty[profile] / m_tt[profile];
            if config.require_negative_ols_slope && candidate_slope >= 0.0 {
                continue;
            }
            let sse = (m_yy[profile] - m_ty[profile] * m_ty[profile] / m_tt[profile]).max(0.0);
            let r2 = 1.0 - sse / m_yy[profile];
            let candidate_adjusted = 1.0 - (1.0 - r2) * (n[profile] - 1.0) / (n[profile] - 2.0);
            if !candidate_adjusted.is_finite() {
                continue;
            }
            let candidate_intercept = mean_y[profile] - candidate_slope * mean_t[profile];
            let mut insert_at = None;
            for slot in 0..k {
                if better_prescreen(
                    candidate_adjusted,
                    n[profile] as usize,
                    time,
                    adjusted_r2[[profile, slot]],
                    observed_count[[profile, slot]],
                    start_index[[profile, slot]],
                ) {
                    insert_at = Some(slot);
                    break;
                }
            }
            if let Some(slot) = insert_at {
                for shift in (slot + 1..k).rev() {
                    start_index[[profile, shift]] = start_index[[profile, shift - 1]];
                    intercept[[profile, shift]] = intercept[[profile, shift - 1]];
                    slope[[profile, shift]] = slope[[profile, shift - 1]];
                    adjusted_r2[[profile, shift]] = adjusted_r2[[profile, shift - 1]];
                    observed_count[[profile, shift]] = observed_count[[profile, shift - 1]];
                    total_count[[profile, shift]] = total_count[[profile, shift - 1]];
                }
                start_index[[profile, slot]] = time as i64;
                intercept[[profile, slot]] = candidate_intercept;
                slope[[profile, slot]] = candidate_slope;
                adjusted_r2[[profile, slot]] = candidate_adjusted;
                observed_count[[profile, slot]] = n[profile] as usize;
                total_count[[profile, slot]] = total[profile];
            }
        }
    }

    Ok(TerminalPrescreenBatch {
        start_index,
        intercept,
        slope,
        adjusted_r2,
        observed_count,
        total_count,
    })
}

fn criterion_value(criterion: LikelihoodCriterion, log_likelihood: f64, n: usize) -> f64 {
    const PARAMETERS: f64 = 3.0;
    if !log_likelihood.is_finite() || n == 0 {
        return f64::INFINITY;
    }
    let aic = 2.0 * PARAMETERS - 2.0 * log_likelihood;
    match criterion {
        LikelihoodCriterion::Aic => aic,
        LikelihoodCriterion::Aicc => {
            if n <= PARAMETERS as usize + 1 {
                f64::INFINITY
            } else {
                aic + 2.0 * PARAMETERS * (PARAMETERS + 1.0) / (n as f64 - PARAMETERS - 1.0)
            }
        }
        LikelihoodCriterion::Bic => PARAMETERS * (n as f64).ln() - 2.0 * log_likelihood,
    }
}

/// Fit the OLS shortlist in bounded candidate tiles and select by the configured
/// likelihood criterion. A candidate must converge, remain finite and identifiable,
/// avoid separation, and have a decaying fitted slope to enter final selection.
pub fn fit_censored_terminal_candidates(
    batch: &BatchInput,
    config: &CensoredTerminalConfig,
) -> Result<CensoredTerminalFitBatch, LikelihoodError> {
    let prescreen = prescreen_terminal_candidates(batch, config)?;
    let (n_profiles, _) = validate_batch_shapes(batch)?;
    let k = config.shortlist_size;
    let shape = (n_profiles, k);
    let mut intercept = Array2::from_elem(shape, f64::NAN);
    let mut slope = Array2::from_elem(shape, f64::NAN);
    let mut sigma = Array2::from_elem(shape, f64::NAN);
    let mut log_likelihood = Array2::from_elem(shape, f64::NAN);
    let mut criterion = Array2::from_elem(shape, f64::INFINITY);
    let mut observed_count = Array2::zeros(shape);
    let mut blq_count = Array2::zeros(shape);
    let mut converged = Array2::from_elem(shape, false);
    let mut iterations = Array2::zeros(shape);
    let mut projected_gradient_norm = Array2::from_elem(shape, f64::NAN);
    let mut boundary_limited = Array2::from_elem(shape, false);
    let mut separation = Array2::from_elem(shape, false);
    let mut insufficient = Array2::from_elem(shape, true);
    let mut finite = Array2::from_elem(shape, false);

    // Candidate tiles are an explicitly allowed bounded execution axis (spec §7.7).
    for tile_start in (0..k).step_by(config.tile_size) {
        let tile_end = (tile_start + config.tile_size).min(k);
        let width = tile_end - tile_start;
        let mut starts = vec![-1_i64; n_profiles * width];
        for profile in 0..n_profiles {
            for local_slot in 0..width {
                starts[profile * width + local_slot] =
                    prescreen.start_index[[profile, tile_start + local_slot]];
            }
        }
        let fit = fit_local_lanes(batch, &starts, width, &config.optimizer)?;
        for profile in 0..n_profiles {
            for local_slot in 0..width {
                let lane = profile * width + local_slot;
                let slot = tile_start + local_slot;
                if starts[lane] < 0 {
                    continue;
                }
                intercept[[profile, slot]] = fit.theta[lane][0];
                slope[[profile, slot]] = fit.theta[lane][1];
                sigma[[profile, slot]] = fit.theta[lane][2].exp();
                log_likelihood[[profile, slot]] = fit.objective[lane];
                observed_count[[profile, slot]] = fit.observed_count[lane];
                blq_count[[profile, slot]] = fit.blq_count[lane];
                converged[[profile, slot]] = fit.converged[lane];
                iterations[[profile, slot]] = fit.iterations[lane];
                projected_gradient_norm[[profile, slot]] = fit.projected_gradient_norm[lane];
                boundary_limited[[profile, slot]] = fit.boundary_limited[lane];
                separation[[profile, slot]] = fit.separation[lane];
                insufficient[[profile, slot]] = !fit.identifiable[lane];
                finite[[profile, slot]] = fit.finite[lane];
                if fit.converged[lane]
                    && fit.identifiable[lane]
                    && fit.finite[lane]
                    && !fit.separation[lane]
                    && fit.theta[lane][1] < 0.0
                {
                    criterion[[profile, slot]] = criterion_value(
                        config.criterion,
                        fit.objective[lane],
                        fit.observed_count[lane] + fit.blq_count[lane],
                    );
                }
            }
        }
    }

    let mut selected_slot = Array2::from_elem((n_profiles, 1), -1_i64);
    let mut selected_start_index = Array2::from_elem((n_profiles, 1), -1_i64);
    for profile in 0..n_profiles {
        for slot in 0..k {
            if !criterion[[profile, slot]].is_finite() {
                continue;
            }
            let old_slot = selected_slot[[profile, 0]];
            let better = old_slot < 0
                || criterion[[profile, slot]] < criterion[[profile, old_slot as usize]]
                || (criterion[[profile, slot]] == criterion[[profile, old_slot as usize]]
                    && (prescreen.total_count[[profile, slot]]
                        > prescreen.total_count[[profile, old_slot as usize]]
                        || (prescreen.total_count[[profile, slot]]
                            == prescreen.total_count[[profile, old_slot as usize]]
                            && prescreen.start_index[[profile, slot]]
                                < prescreen.start_index[[profile, old_slot as usize]])));
            if better {
                selected_slot[[profile, 0]] = slot as i64;
                selected_start_index[[profile, 0]] = prescreen.start_index[[profile, slot]];
            }
        }
    }

    Ok(CensoredTerminalFitBatch {
        prescreen,
        intercept,
        slope,
        sigma,
        log_likelihood,
        criterion_value: criterion,
        observed_count,
        blq_count,
        diagnostics: ConvergenceDiagnosticsBatch {
            converged,
            iterations,
            projected_gradient_norm,
            boundary_limited,
            separation,
            insufficient_quantifiable_information: insufficient,
            finite,
        },
        selected_slot,
        selected_start_index,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn terminal_batch() -> BatchInput {
        let n_profiles = 3;
        let n_time = 10;
        let noise = [
            0.03, -0.04, 0.02, -0.01, 0.04, -0.03, 0.01, -0.02, 0.03, 0.0,
        ];
        BatchInput {
            concentration: Array2::from_shape_fn((n_profiles, n_time), |(profile, time)| {
                if time >= 8 {
                    0.0
                } else {
                    (3.0 - 0.32 * time as f64 + noise[time] + 0.02 * profile as f64).exp()
                }
            }),
            actual_time: Array2::from_shape_fn((n_profiles, n_time), |(_, time)| time as f64),
            nominal_time: None,
            structural: Array2::from_elem((n_profiles, n_time), false),
            observed: Array2::from_shape_fn((n_profiles, n_time), |(_, time)| time < 8),
            blq: Array2::from_shape_fn((n_profiles, n_time), |(_, time)| time >= 8),
            missing: Array2::from_elem((n_profiles, n_time), false),
            excluded: Array2::from_elem((n_profiles, n_time), false),
            lloq: Some(Array2::from_elem((n_profiles, n_time), 1.7)),
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: (0..n_profiles)
                    .map(|profile| ProfileId(format!("P{profile}")))
                    .collect(),
                dose: Array2::ones((n_profiles, 1)),
                route: vec![Route::Extravascular; n_profiles],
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
    fn prescreen_is_bounded_and_ordered_by_ols_score() {
        let batch = terminal_batch();
        let config = CensoredTerminalConfig {
            shortlist_size: 3,
            ..CensoredTerminalConfig::default()
        };
        let result = prescreen_terminal_candidates(&batch, &config).unwrap();
        assert_eq!(result.start_index.dim(), (3, 3));
        for profile in 0..3 {
            assert!(result.start_index[[profile, 0]] >= 1);
            assert!(result.adjusted_r2[[profile, 0]] >= result.adjusted_r2[[profile, 1]]);
            assert!(result.slope.row(profile).iter().all(|&value| value < 0.0));
        }
    }

    #[test]
    fn tiled_candidate_fit_is_invariant_to_tile_width() {
        let batch = terminal_batch();
        let base = CensoredTerminalConfig {
            shortlist_size: 4,
            criterion: LikelihoodCriterion::Bic,
            ..CensoredTerminalConfig::default()
        };
        let tiled = fit_censored_terminal_candidates(
            &batch,
            &CensoredTerminalConfig {
                tile_size: 1,
                ..base
            },
        )
        .unwrap();
        let single_tile = fit_censored_terminal_candidates(
            &batch,
            &CensoredTerminalConfig {
                tile_size: 4,
                ..base
            },
        )
        .unwrap();
        assert_eq!(
            tiled.prescreen.start_index,
            single_tile.prescreen.start_index
        );
        assert_eq!(tiled.selected_start_index, single_tile.selected_start_index);
        for (left, right) in tiled
            .log_likelihood
            .iter()
            .zip(single_tile.log_likelihood.iter())
        {
            if left.is_nan() && right.is_nan() {
                continue;
            }
            assert!((left - right).abs() < 1e-8, "{left} vs {right}");
        }
    }
}
