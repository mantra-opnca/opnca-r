//! Multi-regime cohort shape manifold and functional PCA on elastic SRVF space.
//!
//! Discovers the continuous shape dictionary and heterogeneous sub-manifolds directly
//! from a batch of pharmacokinetic profiles without requiring compartmental differential equations.

#![allow(clippy::needless_range_loop)]

use serde::{Deserialize, Serialize};

use super::srvf::{find_optimal_warping, DiffeomorphicWarping, ElasticCurve, SrvfRepresentation};

/// A functional eigenmode on the tangent space of the SRVF manifold.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShapeEigenmode {
    pub mode_index: usize,
    pub singular_value: f64,
    pub variance_explained_ratio: f64,
    pub eigenfunction_q: Vec<f64>,
}

/// Cohort temporal feature evidence density map E_cohort(t) in [0, 1].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortFeatureEvidenceMap {
    pub time_grid: Vec<f64>,
    pub evidence_density: Vec<f64>,
    pub cohort_apex_curvature: f64,
}

impl CohortFeatureEvidenceMap {
    /// Build evidence map by collating detected features across all cohort profiles.
    pub fn build(profiles: &[(Vec<f64>, Vec<f64>)], grid_size: usize) -> Self {
        let k = grid_size.max(24);
        let mut t_max: f64 = 0.0;
        for (times, _) in profiles {
            if let Some(&last) = times.last() {
                if last > t_max {
                    t_max = last;
                }
            }
        }
        if t_max <= 0.0 {
            t_max = 24.0;
        }

        let mut time_grid = Vec::with_capacity(k);
        for i in 0..k {
            time_grid.push((i as f64 / (k - 1) as f64) * t_max);
        }

        let mut feature_times = Vec::new();
        let mut peak_kappas = Vec::new();

        for (times, concs) in profiles {
            if times.len() < 3 {
                continue;
            }
            let curve = ElasticCurve::new(times.clone(), concs.clone()).resample_uniform(k);
            let diag = super::features::extract_morphological_features(&curve, times);
            peak_kappas.push(diag.primary_peak.dimensionless_curvature);

            // Record primary peak time
            feature_times.push(diag.primary_peak.time);

            // Record secondary rebound hump peak & nadir times
            for hump in &diag.rebound_humps {
                feature_times.push(hump.peak_time);
                feature_times.push(hump.preceding_nadir_time);
            }

            // Record TMDD inflection times
            for infl in &diag.log_inflections {
                feature_times.push(infl.time);
            }
        }

        // Gaussian kernel density estimation of feature density
        let bandwidth = (t_max / 15.0).max(0.2);
        let n_profiles = profiles.len().max(1) as f64;
        let mut density = Vec::with_capacity(k);

        for &t in &time_grid {
            let mut sum_k = 0.0;
            for &ft in &feature_times {
                let dt = (t - ft) / bandwidth;
                sum_k += (-0.5 * dt * dt).exp();
            }
            let e_val = (sum_k / (n_profiles * 1.5)).clamp(0.0, 1.0);
            density.push(e_val);
        }

        let mut sorted_kappas = peak_kappas;
        sorted_kappas.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let cohort_kappa = if !sorted_kappas.is_empty() {
            let idx = (sorted_kappas.len() as f64 * 0.8) as usize;
            sorted_kappas[idx.min(sorted_kappas.len() - 1)]
        } else {
            1.0
        };

        Self {
            time_grid,
            evidence_density: density,
            cohort_apex_curvature: cohort_kappa,
        }
    }

    /// Evaluate evidence E(t) in [0, 1] at any continuous time t.
    pub fn evaluate_at(&self, t: f64) -> f64 {
        let n = self.time_grid.len();
        if n == 0 {
            return 0.0;
        }
        if t <= self.time_grid[0] {
            return self.evidence_density[0];
        }
        if t >= self.time_grid[n - 1] {
            return self.evidence_density[n - 1];
        }

        let idx = match self
            .time_grid
            .binary_search_by(|probe| probe.partial_cmp(&t).unwrap())
        {
            Ok(exact) => return self.evidence_density[exact],
            Err(ins) => ins.saturating_sub(1),
        };

        let t0 = self.time_grid[idx];
        let t1 = self.time_grid[idx + 1];
        let dt = (t1 - t0).max(1e-12);
        let alpha = (t - t0) / dt;
        (1.0 - alpha) * self.evidence_density[idx] + alpha * self.evidence_density[idx + 1]
    }
}

/// Learned cohort shape dictionary on the quotient elastic shape space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortShapeDictionary {
    pub time_grid: Vec<f64>,
    pub karcher_mean_srvf: SrvfRepresentation,
    pub karcher_mean_curve: ElasticCurve,
    pub eigenmodes: Vec<ShapeEigenmode>,
    pub mean_initial_concentration_ratio: f64,
    pub evidence_map: CohortFeatureEvidenceMap,
}

/// Latent coordinates and shape regime for one profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProfileLatentCoordinates {
    pub amplitude_scale: f64,
    pub latent_z: Vec<f64>,
    pub reconstruction_error_l2: f64,
    pub warping: DiffeomorphicWarping,
}

impl CohortShapeDictionary {
    /// Fit a cohort shape dictionary from a collection of discrete profiles.
    /// `profiles` is a slice of `(times, concentrations)`.
    pub fn fit_from_cohort(
        profiles: &[(Vec<f64>, Vec<f64>)],
        grid_size: usize,
        max_modes: usize,
    ) -> Result<Self, String> {
        let n_profiles = profiles.len();
        if n_profiles < 1 {
            return Err("At least 1 profile required to fit shape dictionary".into());
        }

        // Determine common time support [0, tau]
        let t_min = 0.0;
        let mut t_max: f64 = 0.0;
        for (times, _) in profiles {
            if let Some(&last) = times.last() {
                if last > t_max {
                    t_max = last;
                }
            }
        }
        if t_max <= 0.0 {
            t_max = 24.0;
        }

        let k = grid_size.max(24);
        let mut common_time = Vec::with_capacity(k);
        for i in 0..k {
            common_time.push(t_min + (i as f64 / (k - 1) as f64) * t_max);
        }

        // Resample and normalize each profile
        let mut elastic_curves = Vec::with_capacity(n_profiles);
        let mut srvfs = Vec::with_capacity(n_profiles);
        let mut initial_ratios = Vec::with_capacity(n_profiles);

        for (times, concs) in profiles {
            if times.len() < 2 {
                continue;
            }
            let raw_curve = ElasticCurve::new(times.clone(), concs.clone());
            let uniform = raw_curve.resample_uniform(k);

            let max_c = uniform
                .values
                .iter()
                .cloned()
                .fold(0.0f64, f64::max)
                .max(1e-6);
            let norm_values: Vec<f64> = uniform.values.iter().map(|&v| v / max_c).collect();
            initial_ratios.push(norm_values[0]);

            let norm_curve = ElasticCurve::new(common_time.clone(), norm_values);
            let srvf = norm_curve.to_srvf();
            elastic_curves.push(norm_curve);
            srvfs.push(srvf);
        }

        if srvfs.is_empty() {
            return Err("No valid profiles could be resampled".into());
        }

        let actual_n = srvfs.len();
        let mean_init_ratio = initial_ratios.iter().sum::<f64>() / (actual_n as f64);

        // Compute Karcher mean SRVF iteratively
        let mut mean_q = srvfs[0].clone();
        for _iter in 0..5 {
            let mut sum_warped_q = vec![0.0; k];
            for srvf in &srvfs {
                let warp = find_optimal_warping(&mean_q, srvf, k);
                let warped = srvf.warp(&warp);
                for i in 0..k {
                    sum_warped_q[i] += warped.q_values[i];
                }
            }
            for i in 0..k {
                mean_q.q_values[i] = sum_warped_q[i] / (actual_n as f64);
            }
        }

        let mean_curve = mean_q.to_curve();

        // Compute tangent vectors v_i = warped_q_i - mean_q
        let mut tangent_matrix = vec![vec![0.0; k]; actual_n];
        for (i, srvf) in srvfs.iter().enumerate() {
            let warp = find_optimal_warping(&mean_q, srvf, k);
            let warped = srvf.warp(&warp);
            for j in 0..k {
                tangent_matrix[i][j] = warped.q_values[j] - mean_q.q_values[j];
            }
        }

        // Functional PCA via Covariance Eigendecomposition on Tangent Matrix (actual_n x k)
        // Covariance C = 1/N * T^T * T (k x k)
        let mut cov = vec![vec![0.0; k]; k];
        for i in 0..actual_n {
            for j1 in 0..k {
                for j2 in 0..k {
                    cov[j1][j2] +=
                        tangent_matrix[i][j1] * tangent_matrix[i][j2] / (actual_n as f64);
                }
            }
        }

        // Power iteration / orthogonal deflation to extract top eigenmodes
        let num_modes = max_modes.min(actual_n).min(k).max(1);
        let mut eigenmodes = Vec::with_capacity(num_modes);
        let mut total_variance = 0.0;
        for i in 0..k {
            total_variance += cov[i][i];
        }
        total_variance = total_variance.max(1e-12);

        let mut current_cov = cov;
        for mode_idx in 0..num_modes {
            // Power iteration for dominant eigenvector
            let mut v = vec![1.0 / (k as f64).sqrt(); k];
            for _ in 0..30 {
                let mut next_v = vec![0.0; k];
                for i in 0..k {
                    for j in 0..k {
                        next_v[i] += current_cov[i][j] * v[j];
                    }
                }
                let norm = next_v.iter().map(|&x| x * x).sum::<f64>().sqrt().max(1e-12);
                for i in 0..k {
                    v[i] = next_v[i] / norm;
                }
            }

            // Eigenvalue lambda = v^T C v
            let mut lambda = 0.0;
            for i in 0..k {
                let mut cv_i = 0.0;
                for j in 0..k {
                    cv_i += current_cov[i][j] * v[j];
                }
                lambda += v[i] * cv_i;
            }
            lambda = lambda.max(0.0);

            let var_ratio = lambda / total_variance;
            eigenmodes.push(ShapeEigenmode {
                mode_index: mode_idx,
                singular_value: lambda.sqrt(),
                variance_explained_ratio: var_ratio,
                eigenfunction_q: v.clone(),
            });

            // Deflate covariance matrix: C_next = C - lambda * (v v^T)
            for i in 0..k {
                for j in 0..k {
                    current_cov[i][j] -= lambda * v[i] * v[j];
                }
            }
        }

        let evidence_map = CohortFeatureEvidenceMap::build(profiles, k);

        Ok(Self {
            time_grid: common_time,
            karcher_mean_srvf: mean_q,
            karcher_mean_curve: mean_curve,
            eigenmodes,
            mean_initial_concentration_ratio: mean_init_ratio,
            evidence_map,
        })
    }

    /// Project an individual profile onto the cohort shape manifold.
    pub fn project_profile(
        &self,
        sample_times: &[f64],
        sample_concs: &[f64],
    ) -> (ElasticCurve, ProfileLatentCoordinates) {
        let k = self.time_grid.len();
        let max_c = sample_concs
            .iter()
            .cloned()
            .fold(0.0f64, f64::max)
            .max(1e-6);

        let raw_curve = ElasticCurve::new(sample_times.to_vec(), sample_concs.to_vec());
        let uniform = raw_curve.resample_uniform(k);
        let norm_values: Vec<f64> = uniform.values.iter().map(|&v| v / max_c).collect();
        let norm_curve = ElasticCurve::new(self.time_grid.clone(), norm_values);
        let srvf = norm_curve.to_srvf();

        // 1. Find optimal warping to Karcher mean
        let warp = find_optimal_warping(&self.karcher_mean_srvf, &srvf, k);
        let warped_srvf = srvf.warp(&warp);

        // 2. Compute tangent vector v = warped_srvf - mean_srvf
        let mut tangent = vec![0.0; k];
        for i in 0..k {
            tangent[i] = warped_srvf.q_values[i] - self.karcher_mean_srvf.q_values[i];
        }

        // 3. Project onto eigenmodes
        let mut latent_z = Vec::with_capacity(self.eigenmodes.len());
        let mut reconstructed_q = self.karcher_mean_srvf.q_values.clone();

        for mode in &self.eigenmodes {
            // Dot product <tangent, mode.eigenfunction_q> dt
            let mut coeff = 0.0;
            for i in 1..k {
                let dt = self.time_grid[i] - self.time_grid[i - 1];
                let val_mid = 0.5
                    * (tangent[i - 1] * mode.eigenfunction_q[i - 1]
                        + tangent[i] * mode.eigenfunction_q[i]);
                coeff += val_mid * dt;
            }
            latent_z.push(coeff);

            for i in 0..k {
                reconstructed_q[i] += coeff * mode.eigenfunction_q[i];
            }
        }

        let proj_srvf = SrvfRepresentation {
            time_grid: self.time_grid.clone(),
            q_values: reconstructed_q,
            initial_value: self.mean_initial_concentration_ratio,
        };

        let shape_curve = proj_srvf.to_curve();
        let shape_max = shape_curve
            .values
            .iter()
            .cloned()
            .fold(0.0f64, f64::max)
            .max(1e-6);

        // 4. Robust amplitude scale estimation: c_k ~ A_i * (S(gamma(t_k)) / S_max)
        let mut ratios = Vec::new();
        for (i, &st) in sample_times.iter().enumerate() {
            let u_k = warp.evaluate_at(st);
            let s_k = shape_curve.evaluate_at(u_k) / shape_max;
            let c_k = sample_concs[i];
            if s_k > 0.05 && c_k > 0.0 {
                ratios.push(c_k / s_k);
            }
        }

        let amp_scale = if !ratios.is_empty() {
            ratios.sort_by(|a, b| a.partial_cmp(b).unwrap());
            ratios[ratios.len() / 2]
        } else {
            max_c
        };

        // Construct continuous trajectory on profile time grid: C(t) = amp_scale * (S(gamma(t)) / S_max)
        let mut scaled_values = Vec::with_capacity(k);
        for &t in &self.time_grid {
            let u = warp.evaluate_at(t);
            let s_norm = shape_curve.evaluate_at(u) / shape_max;
            scaled_values.push((s_norm * amp_scale).max(0.0));
        }

        let reconstructed_curve = ElasticCurve::new(self.time_grid.clone(), scaled_values);

        // Compute L2 reconstruction error against observed samples
        let mut err_sq = 0.0;
        for (i, &st) in sample_times.iter().enumerate() {
            let pred = reconstructed_curve.evaluate_at(st);
            let obs = sample_concs[i];
            let diff = obs - pred;
            err_sq += diff * diff;
        }
        let l2_err = (err_sq / (sample_times.len() as f64)).sqrt();

        let coords = ProfileLatentCoordinates {
            amplitude_scale: amp_scale,
            latent_z,
            reconstruction_error_l2: l2_err,
            warping: warp,
        };

        (reconstructed_curve, coords)
    }

    /// Reconstruct continuous ElasticCurve from latent z coordinates.
    pub fn reconstruct_shape_curve(&self, latent_z: &[f64]) -> ElasticCurve {
        let k = self.time_grid.len();
        let mut reconstructed_q = self.karcher_mean_srvf.q_values.clone();

        for (mode_idx, mode) in self.eigenmodes.iter().enumerate() {
            let coeff = latent_z.get(mode_idx).copied().unwrap_or(0.0);
            for i in 0..k {
                reconstructed_q[i] += coeff * mode.eigenfunction_q[i];
            }
        }

        let proj_srvf = SrvfRepresentation {
            time_grid: self.time_grid.clone(),
            q_values: reconstructed_q,
            initial_value: self.mean_initial_concentration_ratio,
        };

        proj_srvf.to_curve()
    }

    /// Evaluate log-prior probability ln p(z | Sigma_cohort).
    pub fn prior_log_pdf(&self, latent_z: &[f64]) -> f64 {
        let mut log_p = 0.0;
        for (mode_idx, mode) in self.eigenmodes.iter().enumerate() {
            let z = latent_z.get(mode_idx).copied().unwrap_or(0.0);
            let var = (mode.singular_value * mode.singular_value).max(1e-4);
            log_p += -0.5 * (z * z / var) - 0.5 * var.ln();
        }
        log_p
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cohort_shape_dictionary_learning() {
        // Construct synthetic cohort: 5 subjects with slight variations in Tmax and clearance
        let mut profiles = Vec::new();
        for s in 0..5 {
            let tmax = 1.5 + (s as f64) * 0.2;
            let ke = 0.15 + (s as f64) * 0.02;
            let times = vec![0.0, 0.5, 1.0, 1.5, 2.0, 4.0, 8.0, 12.0];
            let mut concs = Vec::new();
            for &t in &times {
                let c = if t <= tmax {
                    12.0 * (t / tmax)
                } else {
                    12.0 * (-(ke * (t - tmax))).exp()
                };
                concs.push(c);
            }
            profiles.push((times, concs));
        }

        let dict = CohortShapeDictionary::fit_from_cohort(&profiles, 32, 3).unwrap();

        assert_eq!(dict.time_grid.len(), 32);
        assert!(!dict.eigenmodes.is_empty());
        assert!(dict.eigenmodes[0].variance_explained_ratio > 0.0);

        // Project subject 0
        let (proj_curve, coords) = dict.project_profile(&profiles[0].0, &profiles[0].1);
        assert_eq!(proj_curve.time_grid.len(), 32);
        assert!(coords.reconstruction_error_l2 < 2.0);
    }
}
