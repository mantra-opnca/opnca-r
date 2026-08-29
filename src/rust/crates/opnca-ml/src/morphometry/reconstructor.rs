//! Reconstructor implementation for cohort shape manifolds.
//!
//! Provides `CohortMorphometryReconstructor` implementing `ProfileReconstructor`,
//! enabling model-assisted clean curve reconstruction and exact NCA parameter derivation.

#![allow(clippy::needless_range_loop)]

use std::ops::Range;

use ndarray::{Array2, Array3};
use opnca_types::BatchInput;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::attribution::evaluate_feature_attribution;
use super::manifold::CohortShapeDictionary;
use crate::reconstruction::{
    completed_tile_from_draws, resolve_query_grid, PointReliabilityDiagnostics,
    ProfileReconstructor, ReconstructionDiagnostics, ReconstructionProvenance,
    ReconstructionRequest, ReconstructionTile,
};
use crate::MlError;

/// Configuration for cohort morphometry reconstruction.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CohortMorphometryConfig {
    pub grid_size: usize,
    pub max_eigenmodes: usize,
    /// Base smoothing penalty lambda_0 for adaptive spline regularization.
    pub base_smoothing_penalty: f64,
    /// Relative relaxation of smoothing penalty in regions with high cohort feature support.
    pub cohort_feature_relaxation: f64,
    /// Assumed relative bioanalytical assay CV (sigma_assay / c).
    pub assay_cv: f64,
    /// Outlier z-score threshold for isolated spike rejection.
    pub spike_z_threshold: f64,
    /// Cohort feature evidence threshold above which a secondary peak is confirmed.
    pub cohort_evidence_threshold: f64,
    /// Weight applied to one-sided penalty for BLQ observations (c <= LLOQ).
    pub blq_penalty_weight: f64,
    /// Correlation length scale rho for continuous Matérn-5/2 spatial covariance.
    pub correlation_length_scale: f64,
    /// Prior variance scale for continuous geodesic smoothing.
    pub prior_smoothing_scale: f64,
    /// Step size scale for functional MCMC proposals.
    pub mcmc_step_size: f64,
    /// Number of MCMC posterior draws to generate.
    pub mcmc_draws: usize,
}

impl Default for CohortMorphometryConfig {
    fn default() -> Self {
        Self {
            grid_size: 48,
            max_eigenmodes: 4,
            base_smoothing_penalty: 16.0,
            cohort_feature_relaxation: 0.85,
            assay_cv: 0.10,
            spike_z_threshold: 3.5,
            cohort_evidence_threshold: 0.20,
            blq_penalty_weight: 1.0,
            correlation_length_scale: 0.20,
            prior_smoothing_scale: 0.10,
            mcmc_step_size: 0.12,
            mcmc_draws: 20,
        }
    }
}

/// Profile reconstructor based on cohort shape manifolds.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortMorphometryReconstructor {
    pub config: CohortMorphometryConfig,
}

/// Masked profile data extracted from a batch.
#[derive(Debug, Clone, PartialEq)]
pub struct MaskedProfileData {
    pub times: Vec<f64>,
    pub concentrations: Vec<f64>,
    pub observed_mask: Vec<bool>,
    pub blq_mask: Vec<bool>,
}

impl CohortMorphometryReconstructor {
    pub fn new(config: CohortMorphometryConfig) -> Self {
        Self { config }
    }

    /// Fit a dictionary and extract profiles from a batch.
    pub fn extract_batch_profiles(batch: &BatchInput) -> Vec<(Vec<f64>, Vec<f64>)> {
        let (n_profiles, n_times) = batch.concentration.dim();
        let mut profiles = Vec::with_capacity(n_profiles);

        for p in 0..n_profiles {
            let mut times = Vec::new();
            let mut concs = Vec::new();
            for t in 0..n_times {
                if !batch.structural[[p, t]] && !batch.missing[[p, t]] && !batch.excluded[[p, t]] {
                    let time_val = batch.actual_time[[p, t]];
                    let conc_val = if batch.blq[[p, t]] {
                        0.0
                    } else {
                        batch.concentration[[p, t]]
                    };
                    times.push(time_val);
                    concs.push(conc_val);
                }
            }
            profiles.push((times, concs));
        }

        profiles
    }

    /// Extract full profile data including observation, BLQ, and missing masks.
    pub fn extract_batch_profiles_with_masks(batch: &BatchInput) -> Vec<MaskedProfileData> {
        let (n_profiles, n_times) = batch.concentration.dim();
        let mut profiles = Vec::with_capacity(n_profiles);

        for p in 0..n_profiles {
            let mut times = Vec::new();
            let mut concs = Vec::new();
            let mut obs_mask = Vec::new();
            let mut blq_mask = Vec::new();

            for t in 0..n_times {
                if !batch.structural[[p, t]] && !batch.excluded[[p, t]] {
                    let time_val = batch.actual_time[[p, t]];
                    let is_missing = batch.missing[[p, t]];
                    let is_blq = batch.blq[[p, t]];
                    let is_observed = batch.observed[[p, t]] && !is_missing;

                    let conc_val = if is_blq || is_missing {
                        0.0
                    } else {
                        batch.concentration[[p, t]]
                    };

                    times.push(time_val);
                    concs.push(conc_val);
                    obs_mask.push(is_observed);
                    blq_mask.push(is_blq);
                }
            }
            profiles.push(MaskedProfileData {
                times,
                concentrations: concs,
                observed_mask: obs_mask,
                blq_mask,
            });
        }

        profiles
    }
}

impl ProfileReconstructor for CohortMorphometryReconstructor {
    type Error = MlError;

    fn reconstruct_tile(
        &self,
        request: &ReconstructionRequest<'_>,
        draw_range: Range<usize>,
    ) -> Result<ReconstructionTile, Self::Error> {
        request.validate()?;
        let query_grids = resolve_query_grid(request.batch, request.query_grid)?;
        let n_profiles = request.batch.concentration.dim().0;
        let draw_count = draw_range.len();

        let max_query_len = query_grids
            .iter()
            .map(|grid| grid.len())
            .max()
            .unwrap_or(0)
            .max(1);

        // 1. Extract cohort profiles and fit shape dictionary + evidence map
        let raw_profiles = Self::extract_batch_profiles(request.batch);
        let masked_profiles = Self::extract_batch_profiles_with_masks(request.batch);
        let dict = CohortShapeDictionary::fit_from_cohort(
            &raw_profiles,
            self.config.grid_size,
            self.config.max_eigenmodes,
        )
        .map_err(|e| {
            MlError::Reconstruction(format!("Failed to fit cohort shape dictionary: {e}"))
        })?;

        // 2. Sample posterior for each profile via MCMC
        let sampler = super::mcmc::CohortShapeSampler::new(&dict, &self.config);
        let mut mcmc_results = Vec::with_capacity(n_profiles);
        let mut attribution_reports = Vec::with_capacity(n_profiles);
        let mut diagnostics = Vec::with_capacity(n_profiles);

        for p in 0..n_profiles {
            let prof_data = &masked_profiles[p];
            let times = &prof_data.times;
            let concs = &prof_data.concentrations;
            let obs_mask = &prof_data.observed_mask;
            let blq_mask = &prof_data.blq_mask;

            if times.len() < 2 {
                return Err(MlError::Reconstruction(format!(
                    "Profile {p} has fewer than 2 active samples"
                )));
            }

            let lloq_val = request.batch.lloq.as_ref().map(|arr| arr[[p, 0]]);
            let seed_p = request.seed.wrapping_add((p as u64) * 31);
            let mcmc_res = sampler.sample_profile(
                times,
                concs,
                obs_mask,
                blq_mask,
                lloq_val,
                draw_count.max(8),
                seed_p,
            );

            let mut report =
                evaluate_feature_attribution(times, concs, &dict, &mcmc_res.central_trajectory);

            // Incorporate MCMC noise probabilities into report
            for i in 0..times.len() {
                if mcmc_res.point_noise_probabilities[i] > 0.5 {
                    report.point_contamination_probabilities[i] =
                        mcmc_res.point_noise_probabilities[i];
                    report.point_reliability_weights[i] = mcmc_res.point_reliability_weights[i];
                    if !report
                        .quality_flags
                        .contains(&opnca_types::QualityFlag::MorphologicalSpikeRejectedAsNoise)
                    {
                        report
                            .quality_flags
                            .push(opnca_types::QualityFlag::MorphologicalSpikeRejectedAsNoise);
                    }
                }
            }

            attribution_reports.push(report);
            let mut warnings = Vec::new();
            if mcmc_res.acceptance_rate < 0.10 {
                warnings.push(format!(
                    "MCMC posterior acceptance rate {:.1}% is unusually low; posterior draws may be poorly mixed and credible intervals unreliable",
                    100.0 * mcmc_res.acceptance_rate
                ));
            } else if mcmc_res.acceptance_rate > 0.70 {
                warnings.push(format!(
                    "MCMC posterior acceptance rate {:.1}% is unusually high; the chain may be under-exploring and credible intervals may be too narrow",
                    100.0 * mcmc_res.acceptance_rate
                ));
            }
            diagnostics.push(ReconstructionDiagnostics {
                context_points: times.len(),
                quantifiable_points: concs.iter().filter(|&&c| c > 0.0).count(),
                blq_points: blq_mask.iter().filter(|&&b| b).count(),
                missing_points: obs_mask.iter().filter(|&&o| !o).count(),
                posterior_latent_sd: Some(self.config.assay_cv),
                out_of_domain_score: Some((1.0 - mcmc_res.acceptance_rate).max(0.0)),
                warnings,
            });
            mcmc_results.push(mcmc_res);
        }

        // 3. Build draw tensor [draw_count, n_profiles, max_query_len]
        let mut draw_tensor = Array3::<f64>::zeros((draw_count, n_profiles, max_query_len));
        let mut obs_log_sd = Array2::<f64>::zeros((draw_count * n_profiles, max_query_len));
        let mut contam_prob = Array2::<f64>::zeros((draw_count * n_profiles, max_query_len));
        let mut rel_weight = Array2::<f64>::zeros((draw_count * n_profiles, max_query_len));
        let mut log_res = Array2::<f64>::zeros((draw_count * n_profiles, max_query_len));

        for p in 0..n_profiles {
            let mcmc_res = &mcmc_results[p];
            let _report = &attribution_reports[p];
            let q_grid = &query_grids[p];
            let (sample_times, _sample_concs) = &raw_profiles[p];

            for (local_draw_idx, draw_num) in draw_range.clone().enumerate() {
                let row_lane = local_draw_idx * n_profiles + p;

                let draw_curve = if draw_num == 0 {
                    // Draw 0: central trajectory (posterior median)
                    &mcmc_res.central_trajectory
                } else {
                    let sample_idx = (draw_num - 1) % mcmc_res.samples.len();
                    &mcmc_res.samples[sample_idx].trajectory
                };

                for (q_idx, &q_t) in q_grid.iter().enumerate() {
                    let clean_val = draw_curve.evaluate_at(q_t).max(0.0);
                    draw_tensor[[local_draw_idx, p, q_idx]] = clean_val;

                    // Point diagnostics for queries matching input times
                    if let Some(obs_idx) =
                        sample_times.iter().position(|&st| (st - q_t).abs() < 1e-5)
                    {
                        let c_prob = mcmc_res.point_noise_probabilities[obs_idx];
                        let r_w = mcmc_res.point_reliability_weights[obs_idx];
                        let log_r = mcmc_res.point_residuals[obs_idx];

                        obs_log_sd[[row_lane, q_idx]] = self.config.assay_cv.ln();
                        contam_prob[[row_lane, q_idx]] = c_prob;
                        rel_weight[[row_lane, q_idx]] = r_w;
                        log_res[[row_lane, q_idx]] = log_r;
                    } else {
                        obs_log_sd[[row_lane, q_idx]] = self.config.assay_cv.ln();
                        contam_prob[[row_lane, q_idx]] = 0.0;
                        rel_weight[[row_lane, q_idx]] = 1.0;
                    }
                }
            }
        }

        let mut tile = completed_tile_from_draws(
            request.batch,
            &query_grids,
            draw_tensor,
            draw_range.start,
            diagnostics,
        )?;

        tile.point_diagnostics = Some(PointReliabilityDiagnostics {
            observation_log_sd: obs_log_sd,
            contamination_probability: contam_prob,
            reliability_weight: rel_weight,
            log_residual: log_res,
        });

        Ok(tile)
    }

    fn provenance(
        &self,
        request: &ReconstructionRequest<'_>,
    ) -> Result<ReconstructionProvenance, Self::Error> {
        let config_json = serde_json::to_string(&self.config).unwrap_or_default();
        let mut hasher = Sha256::new();
        hasher.update(config_json.as_bytes());
        let config_sha256 = format!("{:x}", hasher.finalize());

        let mut q_hasher = Sha256::new();
        let q_json = serde_json::to_string(&request.query_grid).unwrap_or_default();
        q_hasher.update(q_json.as_bytes());
        let q_sha256 = format!("{:x}", q_hasher.finalize());

        Ok(ReconstructionProvenance {
            model_name: "cohort_morphometry_manifold".into(),
            model_version: "v1.0.0".into(),
            checkpoint_sha256: "deterministic_riemannian_srvf".into(),
            config_sha256,
            burn_version: None,
            backend: "ndarray_f64_srvf".into(),
            inference_precision: "f64".into(),
            nca_precision: "f64".into(),
            seed: request.seed,
            draws_requested: request.draws,
            draw_tile_size: request.draw_tile_size,
            query_grid: request.query_grid.clone(),
            query_grid_sha256: q_sha256,
            training_manifest_sha256: "unsupervised_cohort_geometry".into(),
            endpoint_conditioning: None,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    fn make_test_batch() -> BatchInput {
        let conc = Array2::from_shape_vec(
            (2, 6),
            vec![
                0.0, 8.0, 15.0, 10.0, 4.0, 1.0, 0.0, 6.0, 14.0, 9.0, 3.5, 0.8,
            ],
        )
        .unwrap();
        let times = Array2::from_shape_vec(
            (2, 6),
            vec![0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 0.0, 0.5, 1.5, 3.0, 6.0, 12.0],
        )
        .unwrap();
        let structural = Array2::from_elem((2, 6), false);
        let observed = Array2::from_elem((2, 6), true);
        let blq = Array2::from_elem((2, 6), false);
        let missing = Array2::from_elem((2, 6), false);
        let excluded = Array2::from_elem((2, 6), false);

        let metadata = BatchMetadata {
            profile_ids: vec![ProfileId("P1".into()), ProfileId("P2".into())],
            dose: Array2::from_shape_vec((2, 1), vec![100.0, 100.0]).unwrap(),
            route: vec![Route::Extravascular, Route::Extravascular],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification {
                concentration: "mg/L".into(),
                time: "h".into(),
                dose: "mg".into(),
            },
        };

        BatchInput {
            concentration: conc,
            actual_time: times,
            nominal_time: None,
            structural,
            observed,
            blq,
            missing,
            excluded,
            lloq: None,
            metadata,
            layout: AxisLayout::DenseRectangular,
        }
    }

    #[test]
    fn test_reconstructor_tile_generation() {
        let batch = make_test_batch();
        let q_policy = crate::reconstruction::QueryGridPolicy::InputGrid;
        let request = ReconstructionRequest::from_batch(&batch, &q_policy, 4, 4, 42);

        let reconstructor = CohortMorphometryReconstructor::new(CohortMorphometryConfig::default());
        let tile = reconstructor.reconstruct_tile(&request, 0..4).unwrap();

        assert_eq!(tile.layout.draw_count, 4);
        assert_eq!(tile.layout.original_profiles, 2);
        assert_eq!(tile.batch.concentration.dim().0, 8); // 4 draws * 2 profiles
    }
}
