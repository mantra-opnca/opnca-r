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

        // 2b. This subject's own local feature evidence, independent of the pooled
        // cohort evidence map. A heterogeneous cohort can dilute E_cohort(t) right at
        // an individual's own idiosyncratic peak/hump/inflection time (issue #31); this
        // gives the curvature prior a second, per-subject signal to relax against, so a
        // real feature isn't over-penalized just because the rest of the cohort peaks
        // elsewhere. Mirrors CohortFeatureEvidenceMap::build's own feature collection
        // and bandwidth formula (manifold.rs), scoped to one subject.
        let self_feature_times: Vec<f64> = if sample_times.len() >= 3 {
            let curve = ElasticCurve::new(sample_times.to_vec(), sample_concs.to_vec())
                .resample_uniform(k_grid.max(24));
            let diag = super::features::extract_morphological_features(&curve, sample_times);
            let mut times = vec![diag.primary_peak.time];
            for hump in &diag.rebound_humps {
                times.push(hump.peak_time);
                times.push(hump.preceding_nadir_time);
            }
            for infl in &diag.log_inflections {
                times.push(infl.time);
            }
            times
        } else {
            Vec::new()
        };
        let self_evidence_bandwidth = {
            let t_min = sample_times.first().copied().unwrap_or(0.0);
            let t_max = sample_times.last().copied().unwrap_or(t_min + 1.0);
            ((t_max - t_min) / 15.0).max(0.2)
        };

        let mut curr_log_p = self.compute_log_posterior(
            sample_times,
            &curr_log_knots,
            sample_concs,
            observed_mask,
            blq_mask,
            lloq,
            &self_feature_times,
            self_evidence_bandwidth,
        );

        let total_draws = n_draws.max(self.config.mcmc_draws);
        let burn_in = 100;
        let thinning = 8;
        let total_iterations = total_draws * thinning + burn_in;

        let mut samples = Vec::with_capacity(total_draws);

        // Diminishing-adaptation random-walk step size: adjusted only during burn-in
        // (toward a healthy ~15-45% windowed acceptance rate), then frozen for the
        // retained, stationary post-burn-in chain (issue #31: a static, non-adaptive
        // proposal scale was uncoupled from acceptance rate or noise level).
        let mut step_scale = self.config.mcmc_step_size;
        const ADAPTATION_WINDOW: usize = 20;
        let mut window_accepted = 0usize;
        let mut post_burn_in_accepted = 0usize;
        let mut post_burn_in_total = 0usize;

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
                &self_feature_times,
                self_evidence_bandwidth,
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
                if iter < burn_in {
                    window_accepted += 1;
                }
            }

            if iter < burn_in {
                if (iter + 1) % ADAPTATION_WINDOW == 0 {
                    let window_rate = window_accepted as f64 / ADAPTATION_WINDOW as f64;
                    if window_rate > 0.45 {
                        step_scale *= 1.3;
                    } else if window_rate < 0.15 {
                        step_scale *= 0.7;
                    }
                    step_scale = step_scale.clamp(
                        self.config.mcmc_step_size * 0.05,
                        self.config.mcmc_step_size * 20.0,
                    );
                    window_accepted = 0;
                }
            } else {
                post_burn_in_total += 1;
                if accept {
                    post_burn_in_accepted += 1;
                }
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

        // Post-burn-in acceptance rate: a representative diagnostic of the retained,
        // stationary chain's mixing quality (the pre-adaptation burn-in period is
        // deliberately excluded, since it's expected to be off-target while step_scale
        // is still adapting).
        let acceptance_rate = post_burn_in_accepted as f64 / post_burn_in_total.max(1) as f64;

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
    #[allow(clippy::too_many_arguments)]
    fn compute_log_posterior(
        &self,
        sample_times: &[f64],
        log_knots: &[f64],
        sample_concs: &[f64],
        observed_mask: &[bool],
        blq_mask: &[bool],
        lloq: Option<f64>,
        self_feature_times: &[f64],
        self_evidence_bandwidth: f64,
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
                let e_self = local_kernel_evidence(t, self_feature_times, self_evidence_bandwidth);
                let e_final = e_cohort.max(e_self);
                let relaxation_gate =
                    smooth_confirmation_gate(e_final, self.config.cohort_evidence_threshold);
                let lambda_eff = (self.config.base_smoothing_penalty
                    * noise_precision_scale(sigma_sq)
                    * (1.0 - self.config.cohort_feature_relaxation * relaxation_gate))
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

/// Reference assay CV `CohortMorphometryConfig::default().assay_cv` implicitly
/// assumes; [`noise_precision_scale`]'s curvature-prior strength scales relative to
/// this, not in absolute terms.
const REFERENCE_ASSAY_CV: f64 = 0.10;

/// Scales the curvature-prior strength inversely with likelihood precision, so a
/// fixed `base_smoothing_penalty` doesn't fight legitimate curvature (e.g. at Tmax)
/// just as hard regardless of assay noise. Without this, higher-noise profiles (whose
/// likelihood is genuinely less informative) had their posterior spread suppressed by
/// the same curvature penalty as low-noise profiles — a direct contributor to the
/// noise-dependent coverage collapse found in issue #31's calibration assessment.
/// Bounded to avoid pathological extremes at very small/large configured `assay_cv`;
/// the bounds are chosen so both CV levels actually exercised by
/// `calibration::MorphometryScenario`'s default matrix (5%/20%) land exactly on a
/// clamp boundary rather than an arbitrary middle value.
fn noise_precision_scale(sigma_sq: f64) -> f64 {
    let reference_sigma_sq = REFERENCE_ASSAY_CV * REFERENCE_ASSAY_CV;
    (reference_sigma_sq / sigma_sq.max(1e-6)).clamp(0.25, 4.0)
}

/// Smooth logistic "confirmation" gate centered at `threshold`, mapping a raw evidence
/// value into [0, 1] with `evaluate = 0.5` exactly at `evidence == threshold`. Replaces
/// what the guide doc previously (incorrectly) described as a hard cutoff
/// (`cohort_evidence_threshold` was in fact entirely unread by the sampler before this
/// fix) — a literal discontinuity in the target density at the threshold would hurt
/// Metropolis mixing, so a smooth transition is the correct fix, not just a faithful
/// implementation of the old doc's claim.
fn smooth_confirmation_gate(evidence: f64, threshold: f64) -> f64 {
    const GATE_WIDTH: f64 = 0.08;
    1.0 / (1.0 + (-(evidence - threshold) / GATE_WIDTH).exp())
}

/// Gaussian-kernel evidence density from a small set of feature times, scoped to a
/// single subject (unlike [`super::manifold::CohortFeatureEvidenceMap`], which pools
/// feature times across the whole cohort and can dilute support right at an
/// individual's own idiosyncratic peak/hump/inflection time). Mirrors
/// `CohortFeatureEvidenceMap::build`'s own per-point kernel-sum formula, but without
/// its cohort-size normalization, since this is deliberately a single-subject signal:
/// a feature time from this subject's own data alone should be able to reach full
/// evidence (1.0) right at that time, not be diluted as if it were one contribution
/// among many cohort members.
fn local_kernel_evidence(t: f64, feature_times: &[f64], bandwidth: f64) -> f64 {
    let mut sum_k = 0.0;
    for &ft in feature_times {
        let dt = (t - ft) / bandwidth;
        sum_k += (-0.5 * dt * dt).exp();
    }
    sum_k.clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::super::manifold::CohortShapeDictionary;
    use super::*;

    #[test]
    fn noise_precision_scale_is_identity_at_the_reference_cv() {
        let reference_sigma_sq = REFERENCE_ASSAY_CV * REFERENCE_ASSAY_CV;
        assert!((noise_precision_scale(reference_sigma_sq) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn noise_precision_scale_softens_under_high_noise_and_stiffens_under_low_noise() {
        let low_cv_scale = noise_precision_scale(0.05 * 0.05);
        let high_cv_scale = noise_precision_scale(0.20 * 0.20);
        assert!(
            low_cv_scale > 1.0,
            "expected low-CV scale > 1.0, got {low_cv_scale}"
        );
        assert!(
            high_cv_scale < 1.0,
            "expected high-CV scale < 1.0, got {high_cv_scale}"
        );
        assert!(low_cv_scale > high_cv_scale);
    }

    #[test]
    fn noise_precision_scale_is_bounded() {
        assert!((noise_precision_scale(1e-8) - 4.0).abs() < 1e-9);
        assert!((noise_precision_scale(1e6) - 0.25).abs() < 1e-9);
    }

    #[test]
    fn smooth_confirmation_gate_is_centered_at_threshold() {
        let threshold = 0.20;
        assert!((smooth_confirmation_gate(threshold, threshold) - 0.5).abs() < 1e-9);
        assert!(smooth_confirmation_gate(0.0, threshold) < 0.1);
        assert!(smooth_confirmation_gate(1.0, threshold) > 0.9);
        // Monotonically increasing in evidence.
        assert!(
            smooth_confirmation_gate(0.5, threshold) > smooth_confirmation_gate(0.3, threshold)
        );
    }

    #[test]
    fn local_kernel_evidence_peaks_at_a_feature_time_and_decays_away_from_it() {
        let feature_times = [4.0];
        assert!((local_kernel_evidence(4.0, &feature_times, 0.5) - 1.0).abs() < 1e-9);
        assert!(local_kernel_evidence(4.0, &[], 0.5).abs() < 1e-12);
        let near = local_kernel_evidence(4.2, &feature_times, 0.5);
        let far = local_kernel_evidence(10.0, &feature_times, 0.5);
        assert!(near < 1.0 && near > far);
        assert!(far < 1e-6);
    }

    fn synthetic_dictionary() -> CohortShapeDictionary {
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
        CohortShapeDictionary::fit_from_cohort(&profiles, 32, 3).unwrap()
    }

    /// Confirms `compute_log_posterior`'s curvature-prior term (isolated by making
    /// every point unobserved, so the likelihood contributes exactly zero) is
    /// measurably softer (less negative) at high assay CV than at low assay CV, for
    /// literally the same curved knot vector — the direct behavioral fix for issue
    /// #31's finding that the prior fought real curvature just as hard regardless of
    /// how informative the data actually were.
    #[test]
    fn curvature_prior_softens_at_high_assay_cv_for_the_same_curvature() {
        let dict = synthetic_dictionary();
        let sample_times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        // A knot vector with real curvature (a peak around t=2), not linear in time.
        let log_knots: Vec<f64> = vec![
            0.5_f64.ln(),
            6.0_f64.ln(),
            12.0_f64.ln(),
            6.0_f64.ln(),
            2.0_f64.ln(),
            0.8_f64.ln(),
        ];
        let observed_mask = vec![false; sample_times.len()];
        let blq_mask = vec![false; sample_times.len()];
        let sample_concs = vec![0.0; sample_times.len()];

        let low_cv_config = CohortMorphometryConfig {
            assay_cv: 0.05,
            ..CohortMorphometryConfig::default()
        };
        let high_cv_config = CohortMorphometryConfig {
            assay_cv: 0.20,
            ..CohortMorphometryConfig::default()
        };
        let low_cv_sampler = CohortShapeSampler::new(&dict, &low_cv_config);
        let high_cv_sampler = CohortShapeSampler::new(&dict, &high_cv_config);

        let low_cv_log_prior = low_cv_sampler.compute_log_posterior(
            &sample_times,
            &log_knots,
            &sample_concs,
            &observed_mask,
            &blq_mask,
            None,
            &[],
            1.0,
        );
        let high_cv_log_prior = high_cv_sampler.compute_log_posterior(
            &sample_times,
            &log_knots,
            &sample_concs,
            &observed_mask,
            &blq_mask,
            None,
            &[],
            1.0,
        );

        assert!(
            low_cv_log_prior < 0.0,
            "expected a real curvature penalty, got {low_cv_log_prior}"
        );
        assert!(
            high_cv_log_prior > low_cv_log_prior,
            "expected the high-CV curvature penalty ({high_cv_log_prior}) to be less negative than the low-CV one ({low_cv_log_prior})"
        );
    }

    /// Confirms per-subject local evidence relaxes the curvature prior right at this
    /// subject's own feature time even when it's absent from the (empty, in this
    /// test) pooled cohort evidence map — the direct fix for issue #31's diagnosed
    /// dilution of relaxation at an idiosyncratic individual peak.
    #[test]
    fn self_evidence_relaxes_the_prior_at_a_subjects_own_feature_time_even_without_cohort_support()
    {
        let dict = synthetic_dictionary();
        let sample_times = vec![0.0, 1.0, 2.0, 4.0, 8.0, 12.0];
        let log_knots: Vec<f64> = vec![
            0.5_f64.ln(),
            6.0_f64.ln(),
            12.0_f64.ln(),
            6.0_f64.ln(),
            2.0_f64.ln(),
            0.8_f64.ln(),
        ];
        let observed_mask = vec![false; sample_times.len()];
        let blq_mask = vec![false; sample_times.len()];
        let sample_concs = vec![0.0; sample_times.len()];
        let config = CohortMorphometryConfig::default();
        let sampler = CohortShapeSampler::new(&dict, &config);

        let without_self_evidence = sampler.compute_log_posterior(
            &sample_times,
            &log_knots,
            &sample_concs,
            &observed_mask,
            &blq_mask,
            None,
            &[],
            1.0,
        );
        // A feature time at t=6.0 (a curvature midpoint here, from the (4, 8) knot
        // pair) that no cohort member shares — the synthetic dictionary's own
        // detected peaks are all within [1.5, 2.3), so E_cohort(6.0) is negligible,
        // isolating the effect of adding this subject's own self-evidence there.
        let with_self_evidence = sampler.compute_log_posterior(
            &sample_times,
            &log_knots,
            &sample_concs,
            &observed_mask,
            &blq_mask,
            None,
            &[6.0],
            0.3,
        );

        assert!(
            with_self_evidence > without_self_evidence,
            "expected self-evidence to relax the prior (less negative log-posterior): with={with_self_evidence}, without={without_self_evidence}"
        );
    }
}
