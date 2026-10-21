//! Scientific handling policy types (spec §11.6), independent of both engines and of
//! any backend. An [`ExecutionPlan`] is the single object that fully determines what a
//! run computes and how; it is meant to be serialized and embedded in output
//! provenance (spec §11.6, §13.7).
//!
//! Only the policy *shapes* and the option values the spec text actually names (the
//! `[integration]`/`[terminal]`/`[blq]`/`[missingness]` TOML example in spec §13.5, the
//! BLQ policy list in spec §8.2, and the compatibility-mode note in spec §7.4) are
//! implemented here. Phase 7 applies conventional deterministic BLQ and missingness
//! policies. Phase 8's censored-likelihood and Phase 9's multiple-imputation controls
//! live with `opnca-likelihood` and its presentation layer because they configure
//! explicit statistical models rather than deterministic substitutions.

use opnca_types::MetricId;
use serde::{Deserialize, Serialize};

/// Exposure integration method (spec §1.3, §5.2, §5.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum IntegrationMethod {
    Linear,
    LogDown,
    LinearUpLogDown,
}

/// How the first-moment (AUMC) contribution of a *linearly* integrated segment is
/// formed. Log-integrated segments are unaffected: their moment is always the exact
/// `A⁻·E_log + H²·C⁻·φ₂(q)` (spec §5.5), which is algebraically identical to the
/// Phoenix WinNonlin / PKNCA logarithmic AUMC formula.
///
/// The two linear rules differ per segment by exactly `H²·(C⁺ − C⁻)/6`, so they agree
/// only across constant-concentration segments; under `LinearUpLogDown` the choice
/// affects every rising (absorption-phase) segment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum AumcLinearRule {
    /// Linear trapezoid applied to the sampled moment curve `(t, t·C)`:
    /// `H/2·(A⁻C⁻ + A⁺C⁺)`. This is the Phoenix WinNonlin / PKNCA convention and the
    /// default, so `aumclast`/`aumcinf`/MRT/Vss match those tools on the same data.
    #[default]
    TrapezoidOnMoment,
    /// Exact `∫ t·C(t) dt` for piecewise-linear `C`:
    /// `H/6·[(2A⁻+A⁺)C⁻ + (A⁻+2A⁺)C⁺]` (spec §5.5). Exact for a genuinely linear
    /// concentration ramp, but not what standard NCA tools report.
    ExactPiecewiseLinear,
}

/// How an IV-bolus profile whose first usable sample is after the dose time (no `t = 0`
/// row) is integrated (spec §5.8).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum IvBolusC0Policy {
    /// Back-extrapolate `C0` log-linearly from the first two usable post-dose samples
    /// (`C1 > C2 > 0`) and add the area from the dose time to the first sample, using the
    /// profile's integration method. Flagged `C0BackExtrapolated`. This is the
    /// WinNonlin / PKNCA / NonCompart convention and the default. When `C0` is not
    /// estimable the leading area is omitted and the profile is flagged
    /// `LeadingAreaMissing`.
    #[default]
    BackExtrapolate,
    /// Integrate from the first sample only (the pre-#58 behavior). The profile is
    /// flagged `LeadingAreaMissing`.
    None,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntegrationPolicy {
    pub method: IntegrationMethod,
    /// Bridge across missing internal positions rather than treating the gap as
    /// unusable (spec §5.1, §8.2).
    pub bridge_missing: bool,
    pub actual_time_required: bool,
    /// Linear-segment AUMC formula (see [`AumcLinearRule`]). `#[serde(default)]` so
    /// plans/configs serialized before this field existed still deserialize, taking the
    /// comparator-convention default.
    #[serde(default)]
    pub aumc_linear_rule: AumcLinearRule,
    /// Leading-area handling for IV-bolus profiles without a dose-time sample (see
    /// [`IvBolusC0Policy`]). `#[serde(default)]` for the same reason as above.
    #[serde(default)]
    pub iv_bolus_c0: IvBolusC0Policy,
}

impl Default for IntegrationPolicy {
    fn default() -> Self {
        Self {
            method: IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: AumcLinearRule::default(),
            iv_bolus_c0: IvBolusC0Policy::default(),
        }
    }
}

/// Terminal-phase regression estimator (spec §7). Only ordinary least squares is a
/// Phase 1 concern; censored maximum likelihood (spec §7.7, §8.4) is Phase 8.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum TerminalEstimator {
    Ols,
}

/// Which documented terminal-selection rule ordering to reproduce (spec §7.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompatibilityMode {
    /// Best-adjusted-R² first, then require a decaying slope within tolerance —
    /// PKNCA's documented rule (spec §7.4).
    Pknca,
    /// Require a decaying slope before comparing adjusted R² — a distinct, explicitly
    /// separate selection policy (spec §7.4).
    SignFirst,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TerminalSelectionPolicy {
    pub min_points: usize,
    pub adjusted_r2_tolerance: f64,
    pub exclude_tmax: bool,
    pub require_positive_lambda: bool,
    pub min_adjusted_r2: Option<f64>,
    pub min_half_life_span: Option<f64>,
    pub max_auc_extrapolated_pct: Option<f64>,
    pub estimator: TerminalEstimator,
    pub compatibility: CompatibilityMode,
}

/// Substitution/handling rule for a below-limit-of-quantification observation
/// (spec §8.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlqSubstitution {
    Exclude,
    Zero,
    HalfLloq,
    LloqOverSqrt2,
}

impl BlqSubstitution {
    /// Stable kebab-case label, matching the CLI/config spelling.
    pub fn label(self) -> &'static str {
        match self {
            BlqSubstitution::Exclude => "exclude",
            BlqSubstitution::Zero => "zero",
            BlqSubstitution::HalfLloq => "half-lloq",
            BlqSubstitution::LloqOverSqrt2 => "lloq-over-sqrt2",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlqPolicy {
    pub predose: BlqSubstitution,
    pub postdose: BlqSubstitution,
    pub terminal: BlqSubstitution,
}

/// Ordinary missing-value handling (spec §8.2). Model-assisted policies (censored
/// likelihood, multiple imputation) are separate, explicitly labeled modes introduced
/// in Phase 8/9, not variants here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MissingnessPolicy {
    ExcludeAndBridge,
    ExcludeNoBridge,
}

impl MissingnessPolicy {
    /// Stable kebab-case label, matching the CLI/config spelling.
    pub fn label(self) -> &'static str {
        match self {
            MissingnessPolicy::ExcludeAndBridge => "exclude-and-bridge",
            MissingnessPolicy::ExcludeNoBridge => "exclude-no-bridge",
        }
    }
}

/// Returns `integration` with `bridge_missing` set from the missingness policy, which is
/// the single definition of that derivation shared by plan execution and the
/// bioequivalence/outlier paths.
pub fn effective_integration(
    integration: IntegrationPolicy,
    missingness: MissingnessPolicy,
) -> IntegrationPolicy {
    IntegrationPolicy {
        bridge_missing: missingness == MissingnessPolicy::ExcludeAndBridge,
        ..integration
    }
}

/// Exposure-calculation policy bundle for analyses that consume per-profile exposure
/// (bioequivalence, outlier screening): integration rule plus the conventional BLQ and
/// missingness handling applied to the raw batch before integration. Defaults match the
/// `calculate` defaults (linear-up/log-down, predose BLQ = 0, other BLQ excluded,
/// missing values bridged).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExposureSpec {
    pub integration: IntegrationPolicy,
    pub blq: BlqPolicy,
    pub missingness: MissingnessPolicy,
}

impl Default for ExposureSpec {
    fn default() -> Self {
        Self {
            integration: IntegrationPolicy::default(),
            blq: BlqPolicy {
                predose: BlqSubstitution::Zero,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
            missingness: MissingnessPolicy::ExcludeAndBridge,
        }
    }
}

impl ExposureSpec {
    /// Integration policy with `bridge_missing` derived from [`Self::missingness`].
    pub fn effective_integration(&self) -> IntegrationPolicy {
        effective_integration(self.integration, self.missingness)
    }
}

/// What happens when a requested partial-interval boundary falls outside observed
/// support (spec §5.6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OutOfSupportPolicy {
    Reject,
    Extrapolate,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct IntervalPolicy {
    pub out_of_support: OutOfSupportPolicy,
}

/// Route-dependent identifiability rule (spec §6.4: extravascular dosing cannot
/// identify a systemic `Vss` without route-specific assumptions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutePolicy {
    pub require_identifiable_systemic_volume: bool,
}

/// Numerical-stability settings (spec §7.3, §11.10). Only the Phase 1-relevant subset
/// is modeled; the rest of §11.10's list is later-phase surface.
///
/// Neither field is currently consulted by any engine (see CLAUDE.md's "Known gaps
/// left open on purpose"): `time_origin_centering` is always applied unconditionally
/// regardless of this value, and `deterministic_reduction` has no code path reading it
/// at all. There is also no `[numerical]` `--config` TOML section wired to this struct
/// — only the hardcoded construction sites below ever set it. Changing either field's
/// value currently has no observable effect.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct NumericalPolicy {
    /// Translate each time profile by a shared per-profile anchor before computing
    /// terminal sufficient statistics, to reduce cancellation (spec §7.3).
    pub time_origin_centering: bool,
    pub deterministic_reduction: bool,
}

/// What to compute and retain for diagnostics/explainability (spec §13.4, §13.7).
///
/// Neither field is currently consulted anywhere — `explain`'s candidate table and
/// every gather path always compute the same diagnostics regardless of this policy's
/// value (see CLAUDE.md's "Known gaps left open on purpose").
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticPolicy {
    pub include_terminal_candidates: bool,
    pub include_rejection_reasons: bool,
}

/// Memory allocation and profile chunking policy.
///
/// Controls the target maximum memory footprint during whole-batch tensor execution.
/// A value of `max_memory_bytes: None` indicates unbounded/unlimited memory
/// (single monolithic batch without chunking), which is the execution mode used
/// in all historical benchmark suites.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPolicy {
    /// Target maximum working memory in bytes per tensor batch chunk.
    /// `None` indicates unlimited memory (single monolithic batch without chunking).
    pub max_memory_bytes: Option<usize>,
    /// Explicit profile chunk size override.
    /// If `Some(k)`, forces at most `k` profiles per chunk regardless of memory estimates.
    /// If `None`, chunk size is derived dynamically from `max_memory_bytes` and `max_t`.
    pub profile_chunk_size: Option<usize>,
}

impl Default for MemoryPolicy {
    fn default() -> Self {
        Self {
            max_memory_bytes: Some(512 * 1024 * 1024), // Default: 512 MB target
            profile_chunk_size: None,
        }
    }
}

impl MemoryPolicy {
    /// Unbounded/unlimited memory policy (disables chunking, running entire dataset as one batch).
    pub fn unlimited() -> Self {
        Self {
            max_memory_bytes: None,
            profile_chunk_size: None,
        }
    }

    /// Policy with explicit maximum working memory limit in bytes.
    pub fn with_max_bytes(bytes: usize) -> Self {
        Self {
            max_memory_bytes: Some(bytes),
            profile_chunk_size: None,
        }
    }

    /// Policy with explicit profile chunk size.
    pub fn with_chunk_size(chunk_size: usize) -> Self {
        Self {
            max_memory_bytes: None,
            profile_chunk_size: Some(chunk_size),
        }
    }

    /// Compute effective profile chunk size for a given total profile count `total_profiles` and max time horizon `max_t`.
    pub fn compute_chunk_size(&self, total_profiles: usize, max_t: usize) -> usize {
        if total_profiles == 0 {
            return 0;
        }
        if let Some(explicit) = self.profile_chunk_size {
            return explicit.max(1).min(total_profiles);
        }
        match self.max_memory_bytes {
            None => total_profiles, // Unlimited: single batch
            Some(bytes) => {
                // Estimated peak working footprint per profile: ~120 bytes per cell (f64s + bool masks + intermediate moments/buffers)
                let bytes_per_profile = (max_t.max(1) * 120).max(1);
                let target_profiles = bytes / bytes_per_profile;
                target_profiles.clamp(1, total_profiles)
            }
        }
    }
}

/// Which computation strategy the tensor engine uses for the `Exposure` node
/// (Cmax/Tmax/Cmin/Tmin/AUC-last/AUMC-last). `Apso` reduces each profile
/// through the Associative Pharmacokinetic Summary Operators algebra
/// (`opnca_tensor_engine::apso::segmented_scan_batch`, issue #12) instead of
/// the default fused batch kernel; see
/// docs/guide/14_associative_operators.md for the measured comparison. `Blocked`
/// runs the same fused kernel on a blocked array-of-structures-of-arrays layout
/// (`[N/8, T, 8]`: the values of eight profiles at one sample index are adjacent),
/// which packs the batch before and unpacks the results after the kernel; results
/// are those of `Fused` to rounding. Only consulted by `execute_tensor_plan` — the
/// independently implemented reference engine never reads this field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ExposureStrategy {
    #[default]
    Fused,
    Apso,
    Blocked,
}

/// The complete scientific configuration for one run (spec §11.6).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionPlan {
    pub metrics: Vec<MetricId>,
    pub integration: IntegrationPolicy,
    pub terminal: TerminalSelectionPolicy,
    pub missingness: MissingnessPolicy,
    pub blq: BlqPolicy,
    pub interval: IntervalPolicy,
    pub route: RoutePolicy,
    pub numerical: NumericalPolicy,
    pub diagnostics: DiagnosticPolicy,
    #[serde(default)]
    pub exposure_strategy: ExposureStrategy,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_plan() -> ExecutionPlan {
        ExecutionPlan {
            metrics: vec![MetricId::Cmax, MetricId::AucLast, MetricId::LambdaZ],
            integration: IntegrationPolicy {
                method: IntegrationMethod::LinearUpLogDown,
                bridge_missing: true,
                actual_time_required: true,
                aumc_linear_rule: AumcLinearRule::default(),
                iv_bolus_c0: IvBolusC0Policy::default(),
            },
            terminal: TerminalSelectionPolicy {
                min_points: 3,
                adjusted_r2_tolerance: 1e-4,
                exclude_tmax: true,
                require_positive_lambda: true,
                min_adjusted_r2: Some(0.90),
                min_half_life_span: None,
                max_auc_extrapolated_pct: None,
                estimator: TerminalEstimator::Ols,
                compatibility: CompatibilityMode::Pknca,
            },
            missingness: MissingnessPolicy::ExcludeAndBridge,
            blq: BlqPolicy {
                predose: BlqSubstitution::Zero,
                postdose: BlqSubstitution::Exclude,
                terminal: BlqSubstitution::Exclude,
            },
            interval: IntervalPolicy {
                out_of_support: OutOfSupportPolicy::Reject,
            },
            route: RoutePolicy {
                require_identifiable_systemic_volume: true,
            },
            numerical: NumericalPolicy {
                time_origin_centering: true,
                deterministic_reduction: true,
            },
            diagnostics: DiagnosticPolicy {
                include_terminal_candidates: true,
                include_rejection_reasons: true,
            },
            exposure_strategy: ExposureStrategy::default(),
        }
    }

    #[test]
    fn execution_plan_round_trips_through_serde_json() {
        let plan = sample_plan();
        let json = serde_json::to_string_pretty(&plan).expect("ExecutionPlan must serialize");
        let round_tripped: ExecutionPlan =
            serde_json::from_str(&json).expect("ExecutionPlan must deserialize");
        assert_eq!(round_tripped, plan);
    }

    #[test]
    fn memory_policy_chunk_size_calculation() {
        let unlimited = MemoryPolicy::unlimited();
        assert_eq!(unlimited.compute_chunk_size(1000, 24), 1000);

        let explicit = MemoryPolicy::with_chunk_size(64);
        assert_eq!(explicit.compute_chunk_size(1000, 24), 64);
        assert_eq!(explicit.compute_chunk_size(30, 24), 30);

        // 120 bytes * 24 = 2880 bytes / profile.
        // Budget = 28800 bytes -> 10 profiles
        let budget = MemoryPolicy::with_max_bytes(28800);
        assert_eq!(budget.compute_chunk_size(1000, 24), 10);
    }
}
