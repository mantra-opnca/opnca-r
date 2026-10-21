//! The backend-agnostic tensor-primitive contract (spec §11.3).
//!
//! This crate defines only the trait; it deliberately does not depend on `ndarray` or
//! any other concrete tensor library, so that a future backend does not have to route
//! through today's chosen representation. The `opnca-backend-ndarray` crate is the
//! Phase 1 implementation.
//!
//! # Shape convention
//!
//! Every associated tensor type here is a dense `[profile, time]` batch (spec §3.1's
//! minimal representation). Spec §11.3's own pseudocode keeps every primitive at a
//! uniform `Self::FloatTensor` type, including reductions; a concrete backend cannot
//! literally do that once ranks actually differ; instead this contract keeps every
//! primitive at the same *rank* by requiring reductions along time to return a
//! `[profile, 1]` tensor (a "keepdims" convention) rather than dropping to `[profile]`.
//! This is a deliberate, documented divergence from the spec's abstraction-level
//! pseudocode (which spec §11.2 itself calls "abstractions, not an assumption that an
//! arbitrary dynamic tensor library can always provide every required operation") —
//! not a change to any scientific formula.
//!
//! # What "primitive" means here
//!
//! Per spec §10.1: "Primitive implementations necessarily contain machine-level loops,
//! but their contract and optimization target are whole-array or whole-axis
//! operations." Nothing below is dispatched per profile by calling code; each method
//! is called once per batch. A conforming implementation must not internally recurse
//! into a separate "compute one profile" entry point either — a scan is allowed (and
//! for `previous_valid_index`/`reverse_cumsum_time` unavoidably has a data dependency
//! along time), but it must operate on the whole profile axis at every time step, not
//! iterate profiles one at a time.
pub trait TensorNcaBackend {
    /// Dense `f64` batch tensor, `[profile, time]`.
    type FloatTensor: Clone;
    /// Dense boolean batch tensor, `[profile, time]`.
    type BoolTensor: Clone;
    /// Dense `i64` batch index tensor, `[profile, time]`, with a negative sentinel for
    /// "no such position" (spec §5.1's `J^-` sentinel).
    type IndexTensor: Clone;
    type Error: std::fmt::Debug + std::fmt::Display;

    /// Broadcast a `[profile, 1]` per-profile scalar tensor to `[profile, time_len]`
    /// (spec §4's "Views and shape" primitive family; used, for example, to broadcast
    /// a per-profile time-origin anchor across the time axis per spec §7.3).
    fn broadcast_over_time(
        &self,
        per_profile: &Self::FloatTensor,
        time_len: usize,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Forward first difference along time: `[profile, time]` -> `[profile, time-1]`
    /// (spec §5.1's `H = A+ - A-`).
    fn diff_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error>;

    /// Inclusive prefix sum along time (spec §4's `cumsum`, spec §5.6's `P`).
    fn cumsum_time(&self, values: &Self::FloatTensor) -> Result<Self::FloatTensor, Self::Error>;

    /// Inclusive reverse (suffix) sum along time (spec §4's `reverse_cumsum`, the
    /// `R_t` operator of spec §7.2's sufficient-statistic scans).
    fn reverse_cumsum_time(
        &self,
        values: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// For every time position, the index of the nearest earlier position where `mask`
    /// is true (strictly earlier; sentinel `-1` when no such position exists) — spec
    /// §5.1's `J^-_it = max{s<t : M^usable_is = 1}` exclusive masked prefix-max scan.
    fn previous_valid_index(
        &self,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    /// Gather along time: `output[p, j] = values[p, index[p, j]]`, or a not-a-number
    /// sentinel where `index[p, j]` is the negative "no such position" sentinel or out
    /// of range. Callers must combine the result with a validity mask before using it
    /// in a sum, log, or denominator (spec §3.2, §5.1's `V` mask).
    fn gather_time(
        &self,
        values: &Self::FloatTensor,
        index: &Self::IndexTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Sum of `values` where `mask` is true, reduced along time to `[profile, 1]`
    /// (spec §4's masked `sum` reduction).
    fn masked_sum_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Index of the maximum `values` entry among positions where `mask` is true,
    /// reduced along time to `[profile, 1]`; ties resolve to the earliest index (spec
    /// §6.2's `T_max` "usually earliest maximum" rule); sentinel `-1` when no position
    /// is eligible.
    fn masked_argmax_time(
        &self,
        values: &Self::FloatTensor,
        mask: &Self::BoolTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;

    /// Elementwise `where(mask, when_true, when_false)` (spec §4's masked selection
    /// family; the branch that must not itself trigger a domain error on the
    /// not-taken side, per spec §5.4).
    fn select(
        &self,
        mask: &Self::BoolTensor,
        when_true: &Self::FloatTensor,
        when_false: &Self::FloatTensor,
    ) -> Result<Self::FloatTensor, Self::Error>;

    /// Batched right-sided search (spec §5.6's `j = searchsorted_right(A, boundary) -
    /// 1`): for every `(profile, query)` pair, the index of the last time position `t`
    /// with `values[p, t] <= query[p, k]`, or sentinel `-1` when no such position
    /// exists. `values` must be non-decreasing along time per profile (spec §3.2's
    /// actual-time monotonicity invariant) — the caller's responsibility, not checked
    /// here. Bounded loop over `(time, query)` positions, vectorized across profiles at
    /// every step, matching the same "scan bounded by a small axis, not by profile
    /// count" shape as [`Self::previous_valid_index`].
    fn searchsorted_right_time(
        &self,
        values: &Self::FloatTensor,
        query: &Self::FloatTensor,
    ) -> Result<Self::IndexTensor, Self::Error>;
}

/// Which exposure tensors [`FusedNcaKernels::integrate_segments`] should actually
/// compute (spec §3.5: "Materialize cumulative exposure only when requested metrics
/// need it").
#[derive(Debug, Clone, Copy, Default)]
pub struct ExposureOutputs {
    pub auc: bool,
    pub aumc: bool,
    pub cumulative: bool,
}

/// The fused exposure kernel's output (spec §11.4). `segment_exposure` (the per-segment
/// linear-or-log AUC contribution `E`, zero at invalid segments) and `segment_valid`
/// are always returned — they are the shared basis every other requested tensor is
/// reduced or scanned from, and partial-interval reuse (spec §5.6) needs
/// `segment_exposure` directly rather than only the fully-reduced `auc_last`.
pub struct ExposureTensorSet<B: TensorNcaBackend> {
    pub segment_valid: B::BoolTensor,
    pub segment_exposure: B::FloatTensor,
    pub auc_last: Option<B::FloatTensor>,
    pub aumc_last: Option<B::FloatTensor>,
    pub cumulative_auc: Option<B::FloatTensor>,
}

/// Fully reduced exposure/extrema panel produced by a single whole-batch kernel.
///
/// Unlike [`ExposureTensorSet`], this result deliberately retains no `[profile,
/// time]` intermediates. It is the I/O-aware execution path for callers that need
/// only final per-profile metrics: every field is `[profile, 1]`, and profiles with
/// no usable observation (or no valid segment for exposure fields) contain `NaN`.
/// Keeping this contract separate from `integrate_segments` preserves the latter's
/// segment/cumulative outputs for partial-interval queries and diagnostics.
pub struct ExposureMetricsTensorSet<B: TensorNcaBackend> {
    pub cmax: B::FloatTensor,
    pub tmax: B::FloatTensor,
    pub cmin: B::FloatTensor,
    pub tmin: B::FloatTensor,
    pub clast: B::FloatTensor,
    pub tlast: B::FloatTensor,
    pub auc_last_linear: B::FloatTensor,
    pub aumc_last_linear: B::FloatTensor,
    pub auc_last_hybrid: B::FloatTensor,
    pub aumc_last_hybrid: B::FloatTensor,
    /// Pure log-down rule (`IntegrationMethod::LogDown`): log wherever both
    /// endpoints are positive and differ (rising segments included), linear otherwise.
    pub auc_last_log: B::FloatTensor,
    pub aumc_last_log: B::FloatTensor,
}

/// The fused reverse-scan kernel's output (spec §7.2, §11.4): a numerically stable
/// centered-moment terminal-regression state, each retained at every
/// `[profile, time]` position — position `j`'s entry is the terminal-suffix candidate
/// that starts at `j` and runs through the end of the time axis. `mean_t`/`mean_y` are
/// the suffix's running means of (already caller-centered) time and log-concentration;
/// `m_tt`/`m_ty`/`m_yy` are the running centered sums of squares/cross-products
/// (`Qxx`/`Qxy`/`Qyy` in spec §7.2's notation), maintained via pairwise-merge-style
/// online updates (Welford/Chan/Pébay) rather than raw uncentered sums, to avoid
/// `S_xx - S_x^2/n`-style cancellation — see the associative-operators companion doc
/// (`docs/opnca_associative_pharmacokinetic_operators.md`) §14.
pub struct TerminalStatistics<B: TensorNcaBackend> {
    pub n: B::FloatTensor,
    pub mean_t: B::FloatTensor,
    pub mean_y: B::FloatTensor,
    pub m_tt: B::FloatTensor,
    pub m_ty: B::FloatTensor,
    pub m_yy: B::FloatTensor,
}

/// The selected terminal-regression state produced by the memory-light staged
/// terminal kernel. Every field is `[profile, 1]`; `start_index` is negative and the
/// floating-point fields are `NaN` when no candidate satisfies policy.
///
/// Unlike [`TerminalStatistics`], this type never retains a candidate frontier. The
/// backend scans once to find each profile's policy-eligible best adjusted R², then
/// rescans to apply the exact near-best/sign/lexicographic rule and retain only the
/// selected centered-moment state. Callers can consequently compute detailed
/// diagnostics for one candidate per profile rather than materializing them at every
/// time position.
pub struct TerminalSelectionTensorSet<B: TensorNcaBackend> {
    pub start_index: B::IndexTensor,
    pub anchor: B::FloatTensor,
    pub n: B::FloatTensor,
    pub mean_t: B::FloatTensor,
    pub mean_y: B::FloatTensor,
    pub m_tt: B::FloatTensor,
    pub m_ty: B::FloatTensor,
    pub m_yy: B::FloatTensor,
}

/// Fused scientific kernels (spec §11.4) — first-class backend contracts for
/// computations that would otherwise force callers to materialize and scan several
/// independent temporary tensors. `exposure_metrics` gives an I/O-aware fully reduced
/// observed panel; `integrate_segments` (Phase 3) gives linear and linear-up/log-down
/// exposure integration when segment or cumulative outputs are required (spec §5.2,
/// §5.4, §5.5);
/// `reverse_terminal_statistics` (Phase 4; centered-moment representation adopted
/// post-Phase-5) gives the eager fused reverse centered-moment terminal-regression
/// scan (spec §7.2); `select_terminal_candidate` provides the equivalent staged,
/// memory-light production path when the full candidate frontier is not requested.
pub trait FusedNcaKernels: TensorNcaBackend {
    /// Compute extrema, last-observed values, and linear plus linear-up/log-down
    /// AUC/AUMC reductions in one whole-batch pass without materializing any
    /// `[profile, time]` predecessor, gathered-value, or segment tensors.
    ///
    /// This is intentionally a panel-level kernel: callers needing segment exposure
    /// or cumulative AUC must use [`Self::integrate_segments`] instead. `usable` and
    /// `barrier` have the same semantics as `integrate_segments`. `aumc_linear_rule`
    /// selects the linear-segment first-moment formula (both the linear and the
    /// linear-up/log-down AUMC outputs apply it to their linearly-integrated segments;
    /// log-integrated segments are unaffected).
    fn exposure_metrics(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        barrier: &Self::BoolTensor,
        aumc_linear_rule: opnca_policy::AumcLinearRule,
    ) -> Result<ExposureMetricsTensorSet<Self>, Self::Error>
    where
        Self: Sized;

    /// The same panel as [`Self::exposure_metrics`], computed on a blocked layout
    /// (eight profiles per block, the values of the block at one sample index
    /// adjacent in memory); the inputs and results are in profile order. A backend
    /// without a blocked kernel keeps this default, which runs the profile-major
    /// kernel.
    fn exposure_metrics_blocked(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        barrier: &Self::BoolTensor,
        aumc_linear_rule: opnca_policy::AumcLinearRule,
    ) -> Result<ExposureMetricsTensorSet<Self>, Self::Error>
    where
        Self: Sized,
    {
        self.exposure_metrics(time, conc, usable, barrier, aumc_linear_rule)
    }

    /// Compute segment-level exposure and whichever reductions `requested` asks for,
    /// in one pass over the previous-valid bridging structure (spec §5.1-§5.5).
    /// `usable` is the caller's already-combined `observed & !missing & !excluded`
    /// mask (spec §3.3) — this kernel does not itself know about the individual mask
    /// tensors.
    fn integrate_segments(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        usable: &Self::BoolTensor,
        // Cells that a segment may not cross. This is separate from `usable`:
        // bridgeable missing cells are unusable but not barriers, while structural
        // padding, explicit exclusions, and no-bridge missing cells are barriers.
        barrier: &Self::BoolTensor,
        policy: &opnca_policy::IntegrationPolicy,
        requested: ExposureOutputs,
    ) -> Result<ExposureTensorSet<Self>, Self::Error>
    where
        Self: Sized;

    /// Compute all reverse suffix terminal-regression centered moments together in one
    /// backward pass (spec §7.2), via an online (Welford-style) update rather than raw
    /// sufficient-statistic sums. `time` should already be centered by the caller
    /// (spec §7.3's numerical-stability recommendation, which protects the time axis
    /// specifically); `log_conc` may hold any finite placeholder where `eligible` is
    /// false, since this kernel gates accumulation by `eligible` and never reads
    /// `log_conc` at an ineligible position.
    fn reverse_terminal_statistics(
        &self,
        time: &Self::FloatTensor,
        log_conc: &Self::FloatTensor,
        eligible: &Self::BoolTensor,
    ) -> Result<TerminalStatistics<Self>, Self::Error>
    where
        Self: Sized;

    /// Select one terminal suffix per profile without retaining `[profile, time]`
    /// sufficient-statistic or diagnostic tensors. `time` is actual time and is
    /// centered internally at each profile's last eligible observation; `conc` is
    /// logged only when its cell is eligible. `auc_last`, `clast`, and `tlast` are
    /// `[profile, 1]` inputs used by optional candidate-quality filters.
    ///
    /// The implementation must preserve spec §7.4's compatibility ordering exactly:
    /// PKNCA mode finds best adjusted R² before applying the decay-sign rule, while
    /// SignFirst mode applies the sign rule first. A second reverse scan then chooses
    /// maximum point count, adjusted R², and earliest raw start index among near-best
    /// candidates.
    #[allow(clippy::too_many_arguments)]
    fn select_terminal_candidate(
        &self,
        time: &Self::FloatTensor,
        conc: &Self::FloatTensor,
        eligible: &Self::BoolTensor,
        auc_last: &Self::FloatTensor,
        clast: &Self::FloatTensor,
        tlast: &Self::FloatTensor,
        policy: &opnca_policy::TerminalSelectionPolicy,
    ) -> Result<TerminalSelectionTensorSet<Self>, Self::Error>
    where
        Self: Sized;
}

pub mod apso;
pub use apso::{ApsoExposureSummary, ApsoObservation, OrderedSummary};
