//! The independent profile-wise Rust reference engine (spec §11.5, §12.1).
//!
//! Every metric here is computed by an ordinary `for profile in ... { ... }` loop —
//! the reference engine's whole purpose is to be the naive, obviously-correct
//! implementation the tensor engine's batch-scan formulation is checked against.
//! Nothing in this crate is shared with `opnca-tensor-engine` beyond the plain data
//! types in `opnca-types`/`opnca-policy` (CLAUDE.md's non-negotiable constraint: the
//! two engines must not share algorithm code).

pub mod bioequivalence;
pub mod conventional;
pub mod crossover_anova;
pub mod dose;
pub mod exposure;
pub mod likelihood;
pub mod outliers;
pub mod outliers_stratified;
pub mod snapshot;
pub mod sparse;
pub mod terminal;

use opnca_policy::{IntegrationPolicy, TerminalSelectionPolicy};
use opnca_types::BatchInput;
use terminal::{
    candidates_refit, candidates_rolling, select_terminal, terminal_diagnostics, EligiblePoint,
    TerminalCandidate,
};

pub use dose::{DoseNormalizedResult, DoseResult, SteadyStateResult, UrineResult};
pub use exposure::ExposureMetrics;

/// Which suffix-enumeration strategy the reference engine uses for terminal-slope
/// candidates (spec §11.5, §12.3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReferenceTerminalMode {
    RefitEachSuffix,
    RollingSufficientStatistics,
}

#[derive(Debug, Clone, Copy)]
pub struct ReferenceEngine {
    pub terminal_mode: ReferenceTerminalMode,
}

impl ReferenceEngine {
    pub fn new(terminal_mode: ReferenceTerminalMode) -> Self {
        Self { terminal_mode }
    }
}

/// Cmax/Tmax/linear-AUC-last for one profile (spec §6.2, §5.2) — the "simple metrics"
/// this crate cross-checks against the tensor engine for the Phase 2 gate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SimpleMetrics {
    pub cmax: Option<f64>,
    pub tmax: Option<f64>,
    pub auc_last_linear: Option<f64>,
}

/// Terminal candidates of one profile with their evaluations
/// ([`ReferenceEngine::terminal_candidate_evaluations`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileTerminalCandidates {
    /// Eligible points (time order); candidate `start` indexes into this list.
    pub points: Vec<terminal::EligiblePoint>,
    /// Every candidate with its rejection reasons; empty when there is no AUC basis.
    pub evaluations: Vec<terminal::CandidateEvaluation>,
    /// Time-origin anchor of the candidates' intercepts (last eligible time).
    pub anchor_time: Option<f64>,
}

/// A selected terminal slope, plus half-life/AUC∞/AUMC∞/extrapolation diagnostics
/// (spec §6.3, §7.4), for one profile — or `None` if no candidate met policy.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TerminalResult {
    pub lambda_z: f64,
    pub intercept: f64,
    pub n_points: usize,
    pub adjusted_r2: f64,
    pub half_life: f64,
    pub start_time: f64,
    pub terminal_span: f64,
    pub n_half_lives: f64,
    /// AUC-last/AUMC-last/Clast/Tlast are independent of terminal selection; carried
    /// here for convenience alongside the AUC∞/AUMC∞ values derived from them.
    pub auc_last: f64,
    pub aumc_last: f64,
    pub clast: f64,
    pub tlast: f64,
    pub auc_inf_obs: f64,
    pub auc_inf_pred: f64,
    pub aumc_inf_obs: f64,
    pub aumc_inf_pred: f64,
    pub pct_auc_extrapolated_obs: f64,
}

impl ReferenceEngine {
    /// Compute Cmax, Tmax, and linear-trapezoidal AUC-last for every profile in the
    /// batch, one profile at a time. Concentrations are usable only where `observed`
    /// is true and no structural/BLQ/missing/excluded state is set (spec §3.3).
    /// Phase 7's gather path applies conventional BLQ policy before this method.
    pub fn compute_simple_metrics(&self, batch: &BatchInput) -> Vec<SimpleMetrics> {
        let (n_profiles, n_time) = batch.concentration.dim();
        let mut results = Vec::with_capacity(n_profiles);

        for i in 0..n_profiles {
            let mut cmax: Option<f64> = None;
            let mut cmax_time: Option<f64> = None;
            let mut auc = 0.0_f64;
            let mut has_segment = false;
            let mut previous: Option<(f64, f64)> = None; // (time, concentration)

            for t in 0..n_time {
                let usable = batch.observed[[i, t]]
                    && !batch.structural[[i, t]]
                    && !batch.blq[[i, t]]
                    && !batch.missing[[i, t]]
                    && !batch.excluded[[i, t]];
                if !usable {
                    if batch.structural[[i, t]] || batch.excluded[[i, t]] {
                        previous = None;
                    }
                    continue;
                }
                let time = batch.actual_time[[i, t]];
                let conc = batch.concentration[[i, t]];

                if cmax.map(|c| conc > c).unwrap_or(true) {
                    cmax = Some(conc);
                    cmax_time = Some(time);
                }

                if let Some((prev_time, prev_conc)) = previous {
                    let width = time - prev_time;
                    auc += width * (prev_conc + conc) / 2.0;
                    has_segment = true;
                }
                previous = Some((time, conc));
            }

            results.push(SimpleMetrics {
                cmax,
                tmax: cmax_time,
                auc_last_linear: if has_segment { Some(auc) } else { None },
            });
        }
        results
    }

    /// Build this profile's eligible terminal points: usable, strictly positive
    /// concentration, in ascending time order (spec §7.1). `exclude_tmax_index`, when
    /// given, drops that raw time-axis position and everything before it.
    fn eligible_points(
        &self,
        batch: &BatchInput,
        profile: usize,
        exclude_up_to_and_including: Option<usize>,
    ) -> Vec<EligiblePoint> {
        let n_time = batch.concentration.dim().1;
        let mut points = Vec::new();
        for t in 0..n_time {
            if let Some(cutoff) = exclude_up_to_and_including {
                if t <= cutoff {
                    continue;
                }
            }
            let usable = batch.observed[[profile, t]]
                && !batch.structural[[profile, t]]
                && !batch.blq[[profile, t]]
                && !batch.missing[[profile, t]]
                && !batch.excluded[[profile, t]];
            let conc = batch.concentration[[profile, t]];
            if usable && conc > 0.0 {
                points.push(EligiblePoint {
                    raw_index: t,
                    time: batch.actual_time[[profile, t]],
                    log_conc: conc.ln(),
                });
            }
        }
        points
    }

    fn candidates(&self, points: &[EligiblePoint]) -> Vec<TerminalCandidate> {
        match self.terminal_mode {
            ReferenceTerminalMode::RefitEachSuffix => candidates_refit(points),
            ReferenceTerminalMode::RollingSufficientStatistics => candidates_rolling(points),
        }
    }

    /// The full terminal-suffix candidate frontier for one profile (spec §13.4's
    /// `opnca explain` command) — a thin public wrapper around the private
    /// `eligible_points`/`candidates` this engine's own `compute_terminal` already
    /// uses internally, added for Phase 6 so a caller can inspect every evaluated
    /// candidate, not just the one `compute_terminal` selects. Not new algorithm code.
    pub fn terminal_candidate_frontier(
        &self,
        batch: &BatchInput,
        profile: usize,
        exclude_tmax: bool,
    ) -> (Vec<EligiblePoint>, Vec<TerminalCandidate>) {
        let cmax_index = if exclude_tmax {
            self.simple_metrics_cmax_index(batch, profile)
        } else {
            None
        };
        let points = self.eligible_points(batch, profile, cmax_index);
        let candidates = self.candidates(&points);
        (points, candidates)
    }

    /// Select a terminal slope, and its half-life/AUC∞/AUMC∞/extrapolation
    /// diagnostics, for every profile in the batch (spec §7.4, §6.3), using whichever
    /// candidate-enumeration mode this engine was constructed with. `integration`
    /// picks the AUC/AUMC basis the same way
    /// `opnca_tensor_engine::terminal::TensorEngine::compute_terminal_metrics` does:
    /// `Linear` uses the linear variant, anything else uses the linear-up/log-down
    /// ("hybrid") variant. Returns `None` per profile with no eligible candidate, or
    /// with no AUC/AUMC-last basis at all (fewer than two usable points).
    pub fn compute_terminal(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        policy: &TerminalSelectionPolicy,
    ) -> Vec<Option<TerminalResult>> {
        let n_profiles = batch.concentration.dim().0;
        let exposure = self.compute_exposure_metrics_with_policy(batch, integration);
        let mut results = Vec::with_capacity(n_profiles);

        for (i, e) in exposure.iter().enumerate() {
            let cmax_index = if policy.exclude_tmax {
                self.simple_metrics_cmax_index(batch, i)
            } else {
                None
            };
            let points = self.eligible_points(batch, i, cmax_index);
            let candidates = self.candidates(&points);

            let auc_last = e.auc_last_for(integration.method);
            let aumc_last = e.aumc_last_for(integration.method);

            let selected = match (auc_last, aumc_last, e.clast, e.tlast) {
                (Some(auc_last), Some(aumc_last), Some(clast), Some(tlast)) => select_terminal(
                    &candidates,
                    &points,
                    auc_last,
                    aumc_last,
                    clast,
                    tlast,
                    policy,
                )
                .map(|c| {
                    let diag = terminal_diagnostics(&c, &points, auc_last, aumc_last, clast, tlast);
                    TerminalResult {
                        lambda_z: -c.slope,
                        intercept: c.intercept,
                        n_points: c.n,
                        adjusted_r2: c.adjusted_r2,
                        half_life: diag.half_life,
                        start_time: diag.start_time,
                        terminal_span: diag.terminal_span,
                        n_half_lives: diag.n_half_lives,
                        auc_last,
                        aumc_last,
                        clast,
                        tlast,
                        auc_inf_obs: diag.auc_inf_obs,
                        auc_inf_pred: diag.auc_inf_pred,
                        aumc_inf_obs: diag.aumc_inf_obs,
                        aumc_inf_pred: diag.aumc_inf_pred,
                        pct_auc_extrapolated_obs: diag.pct_auc_extrapolated_obs,
                    }
                }),
                _ => None,
            };
            results.push(selected);
        }
        results
    }

    /// Every terminal candidate of the requested profiles with the selection rules it
    /// failed (spec §13.7 "terminal candidate tables and rejection reasons"), using the
    /// same eligible points, AUC basis and [`terminal::evaluate_terminal_candidates`]
    /// rules as [`Self::compute_terminal`], so the selected entry is exactly what
    /// `compute_terminal` returns. Profile-wise by design (this is the reference
    /// engine); used for secondary, labelled diagnostics.
    pub fn terminal_candidate_evaluations(
        &self,
        batch: &BatchInput,
        integration: &IntegrationPolicy,
        policy: &TerminalSelectionPolicy,
        profiles: &[usize],
    ) -> Vec<ProfileTerminalCandidates> {
        let exposure = self.compute_exposure_metrics_with_policy(batch, integration);
        profiles
            .iter()
            .map(|&i| {
                let cmax_index = if policy.exclude_tmax {
                    self.simple_metrics_cmax_index(batch, i)
                } else {
                    None
                };
                let points = self.eligible_points(batch, i, cmax_index);
                let candidates = self.candidates(&points);
                let e = &exposure[i];
                let evaluations = match (
                    e.auc_last_for(integration.method),
                    e.aumc_last_for(integration.method),
                    e.clast,
                    e.tlast,
                ) {
                    (Some(auc_last), Some(aumc_last), Some(clast), Some(tlast)) => {
                        terminal::evaluate_terminal_candidates(
                            &candidates,
                            &points,
                            auc_last,
                            aumc_last,
                            clast,
                            tlast,
                            policy,
                        )
                    }
                    _ => Vec::new(),
                };
                ProfileTerminalCandidates {
                    anchor_time: points.last().map(|p| p.time),
                    points,
                    evaluations,
                }
            })
            .collect()
    }

    fn simple_metrics_cmax_index(&self, batch: &BatchInput, profile: usize) -> Option<usize> {
        let n_time = batch.concentration.dim().1;
        let mut best: Option<(usize, f64)> = None;
        for t in 0..n_time {
            let usable = batch.observed[[profile, t]]
                && !batch.structural[[profile, t]]
                && !batch.blq[[profile, t]]
                && !batch.missing[[profile, t]]
                && !batch.excluded[[profile, t]];
            if !usable {
                continue;
            }
            let conc = batch.concentration[[profile, t]];
            if best.map(|(_, c)| conc > c).unwrap_or(true) {
                best = Some((t, conc));
            }
        }
        best.map(|(idx, _)| idx)
    }
}
