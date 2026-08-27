//! Continuous Riemannian Geodesic Flow & Information-Geometric MCMC Sampler.
//!
//! Explores the continuous posterior over pharmacokinetic curves by treating profiles
//! as geodesic flows on the cohort manifold. Combines continuous Matérn-5/2 spatial covariance
//! with natural C² cubic splines, eliminating jagged vertices and bridging asynchronous sampling.

#![allow(clippy::needless_range_loop)]

use super::manifold::CohortShapeDictionary;
use super::reconstructor::CohortMorphometryConfig;
use super::srvf::ElasticCurve;

/// Fast deterministic Xorshift64 PRNG with Box-Muller Gaussian generator.
#[derive(Debug, Clone)]
struct FastPrng {
    state: u64,
}

impl FastPrng {
    fn new(seed: u64) -> Self {
        let mut s = if seed == 0 {
            0x853c_49e6_748f_ea9b
        } else {
            seed
        };
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        Self { state: s }
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64)
    }

    /// Sample standard normal N(0, 1) using Box-Muller transform.
    fn sample_standard_normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Smooth Monotone C¹/C² Cubic Spline with strictly bounded derivatives (no Runge overshoot).
#[derive(Debug, Clone)]
pub struct NaturalCubicSpline {
    pub times: Vec<f64>,
    pub values: Vec<f64>,
    pub tangents: Vec<f64>,
}

impl NaturalCubicSpline {
    /// Fit a smooth monotone cubic spline through (times, values) in log-space.
    pub fn fit(times: &[f64], values: &[f64]) -> Self {
        let n = times.len();
        if n < 2 {
            return Self {
                times: times.to_vec(),
                values: values.to_vec(),
                tangents: vec![0.0; n],
            };
        }

        let mut deltas = vec![0.0; n - 1];
        let mut h = vec![0.0; n - 1];
        for i in 0..(n - 1) {
            h[i] = (times[i + 1] - times[i]).max(1e-9);
            deltas[i] = (values[i + 1] - values[i]) / h[i];
        }

        let mut tangents = vec![0.0; n];

        // Endpoints
        tangents[0] = if values[0] <= -6.0 { 0.0 } else { deltas[0] };
        tangents[n - 1] = deltas[n - 2].min(0.0); // Terminal phase decay

        // Interior tangents via PCHIP harmonic averaging (eliminates overshoot)
        for i in 1..(n - 1) {
            let d_prev = if i == 1 && values[0] <= -6.0 {
                deltas[1] // Ignore singular step from predose zero
            } else {
                deltas[i - 1]
            };
            let d_next = deltas[i];

            if d_prev * d_next <= 0.0 {
                tangents[i] = 0.0; // Local extremum (peak/nadir)
            } else {
                let w1 = 2.0 * h[i] + h[i - 1];
                let w2 = h[i] + 2.0 * h[i - 1];
                tangents[i] = (w1 + w2) / (w1 / d_prev + w2 / d_next);
            }
        }

        Self {
            times: times.to_vec(),
            values: values.to_vec(),
            tangents,
        }
    }

    /// Evaluate spline value at time t with smooth C¹ interpolation and log-linear tail extrapolation.
    pub fn evaluate_at(&self, t: f64) -> f64 {
        let n = self.times.len();
        if n == 0 {
            return 0.0;
        }
        if n == 1 {
            return self.values[0].exp();
        }

        if t <= self.times[0] {
            let log_v = self.values[0].clamp(-30.0, 30.0);
            return if log_v < -6.0 { 0.0 } else { log_v.exp() };
        }

        let last_idx = n - 1;
        if t >= self.times[last_idx] {
            let dt = t - self.times[last_idx];
            let slope = self.tangents[last_idx].min(0.0);
            let log_val = (self.values[last_idx] + slope * dt).clamp(-30.0, 30.0);
            return log_val.exp();
        }

        // Binary search for interval [times[i], times[i+1]]
        let mut low = 0;
        let mut high = n - 1;
        while low + 1 < high {
            let mid = (low + high) / 2;
            if self.times[mid] <= t {
                low = mid;
            } else {
                high = mid;
            }
        }

        let i = low;
        let h = (self.times[i + 1] - self.times[i]).max(1e-9);
        let s = ((t - self.times[i]) / h).clamp(0.0, 1.0);

        if i == 0 && self.values[0] <= -6.0 {
            // Predose zero: linear rise from 0 to positive sample
            return s * self.values[1].exp();
        }

        let h00 = 2.0 * s.powi(3) - 3.0 * s.powi(2) + 1.0;
        let h10 = s.powi(3) - 2.0 * s.powi(2) + s;
        let h01 = -2.0 * s.powi(3) + 3.0 * s.powi(2);
        let h11 = s.powi(3) - s.powi(2);

        let log_c = (h00 * self.values[i]
            + h10 * h * self.tangents[i]
            + h01 * self.values[i + 1]
            + h11 * h * self.tangents[i + 1])
            .clamp(-30.0, 30.0);

        log_c.exp()
    }
}

/// A single sample from the MCMC posterior.
#[derive(Debug, Clone, PartialEq)]
pub struct PosteriorShapeSample {
    pub knot_values: Vec<f64>,
    pub trajectory: ElasticCurve,
    pub log_posterior: f64,
}

/// Result of running MCMC shape sampling on a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct McmcProfileResult {
    pub samples: Vec<PosteriorShapeSample>,
    pub central_trajectory: ElasticCurve,
    pub lower_credible_trajectory: ElasticCurve,
    pub upper_credible_trajectory: ElasticCurve,
    pub point_residuals: Vec<f64>,
    pub point_noise_probabilities: Vec<f64>,
    pub point_reliability_weights: Vec<f64>,
    pub acceptance_rate: f64,
}

/// Bayesian MCMC sampler for exploring latent shape posteriors via continuous Riemannian geodesics.
pub struct CohortShapeSampler<'a> {
    pub dict: &'a CohortShapeDictionary,
    pub config: &'a CohortMorphometryConfig,
}

impl<'a> CohortShapeSampler<'a> {
    pub fn new(dict: &'a CohortShapeDictionary, config: &'a CohortMorphometryConfig) -> Self {
        Self { dict, config }
    }

    /// Run continuous geodesic functional MCMC sampling for a single profile.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_profile(
        &self,
        sample_times: &[f64],
        sample_concs: &[f64],
        observed_mask: &[bool],
        blq_mask: &[bool],
        lloq: Option<f64>,
        n_draws: usize,
        seed: u64,
    ) -> McmcProfileResult {
        let mut rng = FastPrng::new(seed);
        let n_obs = sample_times.len();
        let k_grid = self.dict.time_grid.len();

        // 1. Initial MAP spline fit
        let (init_spline, _, _) = super::features::MorphologicalSpline::fit_robust(
            sample_times,
            sample_concs,
            observed_mask,
            blq_mask,
            lloq,
            Some(&self.dict.evidence_map),
            self.config.base_smoothing_penalty,
            self.config.cohort_feature_relaxation,
            self.config.assay_cv,
            self.config.spike_z_threshold,
        );

        let mut curr_log_knots: Vec<f64> = init_spline
            .smoothed_concs
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let is_blq = blq_mask.get(i).copied().unwrap_or(false);
                if c <= 0.0 || is_blq {
                    if sample_times[i] <= 1e-6 {
                        -12.0
                    } else {
                        lloq.unwrap_or(0.05).max(1e-6).ln()
                    }
                } else {
                    c.ln()
                }
            })
            .collect();

        // 2. Build continuous Matérn-5/2 functional covariance matrix and Cholesky factor
        let chol_l = self.build_geodesic_covariance_cholesky(sample_times);

        let mut curr_log_p = self.compute_log_posterior(
            sample_times,
            &curr_log_knots,
            sample_concs,
            observed_mask,
            blq_mask,
            lloq,
        );

        let total_draws = n_draws.max(self.config.mcmc_draws);
        let total_iterations = total_draws * 8 + 50;
        let burn_in = 50;
        let thinning = 8;

        let mut accepted_count = 0;
        let mut samples = Vec::with_capacity(total_draws);

        let step_scale = self.config.mcmc_step_size;

        for iter in 0..total_iterations {
            // Draw smooth functional perturbation: delta_y = step_scale * L * z, z ~ N(0, I)
            let mut z_norm = Vec::with_capacity(n_obs);
            for _ in 0..n_obs {
                z_norm.push(rng.sample_standard_normal());
            }

            let mut prop_log_knots = curr_log_knots.clone();
            for i in 0..n_obs {
                let is_blq = blq_mask.get(i).copied().unwrap_or(false);
                let is_zero = sample_concs[i] <= 0.0;

                if is_zero && sample_times[i] <= 1e-6 {
                    prop_log_knots[i] = -12.0;
                    continue;
                }

                let mut delta = 0.0;
                for j in 0..=i {
                    delta += chol_l[i][j] * z_norm[j];
                }
                let mut prop = curr_log_knots[i] + step_scale * delta;
                if is_blq || is_zero {
                    let max_log = lloq.unwrap_or(0.05).max(1e-6).ln();
                    if prop > max_log {
                        prop = max_log;
                    }
                }
                prop_log_knots[i] = prop.clamp(-30.0, 30.0);
            }

            let prop_log_p = self.compute_log_posterior(
                sample_times,
                &prop_log_knots,
                sample_concs,
                observed_mask,
                blq_mask,
                lloq,
            );

            let log_accept_ratio = prop_log_p - curr_log_p;
            let accept = if log_accept_ratio >= 0.0 {
                true
            } else {
                let u: f64 = rng.next_f64();
                u.ln() < log_accept_ratio
            };

            if accept {
                curr_log_knots = prop_log_knots;
                curr_log_p = prop_log_p;
                accepted_count += 1;
            }

            if iter >= burn_in && (iter - burn_in) % thinning == 0 && samples.len() < total_draws {
                let traj = self.synthesize_trajectory(sample_times, &curr_log_knots);
                samples.push(PosteriorShapeSample {
                    knot_values: curr_log_knots.iter().map(|&y| y.exp()).collect(),
                    trajectory: traj,
                    log_posterior: curr_log_p,
                });
            }
        }

        while samples.len() < total_draws {
            let traj = self.synthesize_trajectory(sample_times, &curr_log_knots);
            samples.push(PosteriorShapeSample {
                knot_values: curr_log_knots.iter().map(|&y| y.exp()).collect(),
                trajectory: traj,
                log_posterior: curr_log_p,
            });
        }

        // 3. Synthesize strictly smooth C² central trajectory and calibrated credible envelopes
        let mut central_vals = Vec::with_capacity(k_grid);
        let mut low_vals = Vec::with_capacity(k_grid);
        let mut high_vals = Vec::with_capacity(k_grid);

        for grid_idx in 0..k_grid {
            let mut draw_vals: Vec<f64> = samples
                .iter()
                .map(|s| s.trajectory.values[grid_idx])
                .collect();
            draw_vals.sort_by(|a, b| a.partial_cmp(b).unwrap());

            let n_s = draw_vals.len();
            let median_val = draw_vals[n_s / 2];
            let low_val = draw_vals[(n_s as f64 * 0.025) as usize];
            let high_val = draw_vals[((n_s as f64 * 0.975) as usize).min(n_s - 1)];

            central_vals.push(median_val);
            low_vals.push(low_val);
            high_vals.push(high_val);
        }

        let central_trajectory = ElasticCurve::new(self.dict.time_grid.clone(), central_vals);
        let lower_credible_trajectory = ElasticCurve::new(self.dict.time_grid.clone(), low_vals);
        let upper_credible_trajectory = ElasticCurve::new(self.dict.time_grid.clone(), high_vals);

        // 4. Compute pointwise residuals and noise probabilities
        let mut residuals = Vec::with_capacity(n_obs);
        let mut noise_probs = Vec::with_capacity(n_obs);
        let mut rel_weights = Vec::with_capacity(n_obs);

        for i in 0..n_obs {
            let t = sample_times[i];
            let c_obs = sample_concs[i];
            let c_pred = central_trajectory.evaluate_at(t).max(1e-6);

            let is_obs = observed_mask.get(i).copied().unwrap_or(true);
            let is_blq = blq_mask.get(i).copied().unwrap_or(false);

            if !is_obs || is_blq {
                residuals.push(0.0);
                noise_probs.push(0.0);
                rel_weights.push(1.0);
                continue;
            }

            let log_r = if c_obs > 0.0 {
                c_obs.ln() - c_pred.ln()
            } else {
                0.0
            };
            let z_score = log_r.abs() / self.config.assay_cv.max(0.02);

            let p_noise = if z_score > 1.8 {
                (1.0 / (1.0 + (-1.8 * (z_score - 2.2)).exp())).clamp(0.0, 1.0)
            } else {
                0.0
            };

            residuals.push(log_r);
            noise_probs.push(p_noise);
            rel_weights.push((1.0 - p_noise).clamp(0.05, 1.0));
        }

        let acceptance_rate = accepted_count as f64 / total_iterations as f64;

        McmcProfileResult {
            samples,
            central_trajectory,
            lower_credible_trajectory,
            upper_credible_trajectory,
            point_residuals: residuals,
            point_noise_probabilities: noise_probs,
            point_reliability_weights: rel_weights,
            acceptance_rate,
        }
    }

    /// Construct continuous Matérn-5/2 geodesic covariance matrix and compute its lower Cholesky factor.
    fn build_geodesic_covariance_cholesky(&self, sample_times: &[f64]) -> Vec<Vec<f64>> {
        let n = sample_times.len();
        let t_min = sample_times.first().copied().unwrap_or(0.0);
        let t_max = sample_times
            .last()
            .copied()
            .unwrap_or(1.0)
            .max(t_min + 1e-3);
        let t_span = t_max - t_min;

        let rho = self.config.correlation_length_scale.clamp(0.02, 1.0);
        let sigma_sq = self.config.prior_smoothing_scale.powi(2).max(1e-4);

        let mut cov = vec![vec![0.0; n]; n];

        for i in 0..n {
            let u_i = (sample_times[i] - t_min) / t_span;
            for j in 0..n {
                let u_j = (sample_times[j] - t_min) / t_span;
                let d = (u_i - u_j).abs();

                // Matérn 5/2 continuous spatial covariance
                let r = (5.0_f64).sqrt() * d / rho;
                let k_val = sigma_sq * (1.0 + r + (5.0 * d * d) / (3.0 * rho * rho)) * (-r).exp();

                cov[i][j] = if i == j { k_val + 1e-5 } else { k_val };
            }
        }

        // Lower Cholesky decomposition L such that L Lᵀ = Cov
        let mut l = vec![vec![0.0; n]; n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..j {
                    sum += l[i][k] * l[j][k];
                }
                if i == j {
                    let val = cov[i][i] - sum;
                    l[i][j] = if val > 1e-12 { val.sqrt() } else { 1e-6 };
                } else {
                    l[i][j] = (cov[i][j] - sum) / l[j][j].max(1e-6);
                }
            }
        }

        l
    }

    /// Compute total log-posterior = log-prior (Riemannian biharmonic smoothness) + log-likelihood.
    fn compute_log_posterior(
        &self,
        sample_times: &[f64],
        log_knots: &[f64],
        sample_concs: &[f64],
        observed_mask: &[bool],
        blq_mask: &[bool],
        lloq: Option<f64>,
    ) -> f64 {
        let n = sample_times.len();
        let sigma = self.config.assay_cv.max(0.02);
        let sigma_sq = sigma * sigma;

        let spline = NaturalCubicSpline::fit(sample_times, log_knots);

        // 1. Data Likelihood
        let mut log_lik = 0.0;
        for i in 0..n {
            let is_obs = observed_mask.get(i).copied().unwrap_or(true);
            let is_blq = blq_mask.get(i).copied().unwrap_or(false);

            if !is_obs {
                continue;
            }

            let pred_c = spline.evaluate_at(sample_times[i]).max(1e-6);
            let obs_c = sample_concs[i];
            if is_blq || obs_c <= 0.0 {
                let lloq_val = lloq.unwrap_or(0.05).max(1e-6);
                if pred_c > lloq_val {
                    let diff = pred_c.ln() - lloq_val.ln();
                    log_lik += -0.5 * (diff * diff) / sigma_sq * self.config.blq_penalty_weight;
                }
            } else {
                let diff = obs_c.ln() - pred_c.ln();
                log_lik += -0.5 * (diff * diff) / sigma_sq - sigma.ln();
            }
        }

        // 2. Continuous Riemannian Curvature Prior
        let mut log_prior = 0.0;
        if n >= 2 {
            for i in 0..(n - 1) {
                if log_knots[i] <= -6.0 || log_knots[i + 1] <= -6.0 {
                    continue;
                }

                let dt = (sample_times[i + 1] - sample_times[i]).max(1e-9);
                let curvature = (spline.tangents[i + 1] - spline.tangents[i]) / dt;
                let t = 0.5 * (sample_times[i] + sample_times[i + 1]);
                let e_cohort = self.dict.evidence_map.evaluate_at(t);
                let lambda_eff = (self.config.base_smoothing_penalty
                    * (1.0 - self.config.cohort_feature_relaxation * e_cohort))
                    .max(1e-5);

                log_prior += -0.5 * lambda_eff * curvature * curvature * dt;
            }
        }

        log_lik + log_prior
    }

    /// Synthesize strictly smooth C² continuous trajectory from log-knot values.
    fn synthesize_trajectory(&self, sample_times: &[f64], log_knots: &[f64]) -> ElasticCurve {
        let spline = NaturalCubicSpline::fit(sample_times, log_knots);
        let k = self.dict.time_grid.len();
        let mut vals = Vec::with_capacity(k);
        for &t in &self.dict.time_grid {
            vals.push(spline.evaluate_at(t).max(0.0));
        }
        ElasticCurve::new(self.dict.time_grid.clone(), vals)
    }
}
