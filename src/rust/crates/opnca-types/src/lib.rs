//! Shared, engine-independent types for `opnca`.
//!
//! These types describe the batch input contract (spec §11.2) and the result/quality
//! model (spec §11.11). They intentionally know nothing about which execution engine
//! (`tensor` or `reference`) or backend produces or consumes them.

use ndarray::{Array2, ArrayD};
use serde::{Deserialize, Serialize};

pub mod strata;
pub use strata::{
    CohortMeanStratumSummary, MetricStratumSummary, ObservationStratumSummary,
    StratifiedCohortMeanReport, StratifiedMetricOutlierReport, StratifiedObservationReport,
    StratifiedTrajectoryReport, StratumMap, StratumStatus, TrajectoryStratumSummary,
    MIN_COHORT_SENSITIVITY_PROFILES, MIN_TRAJECTORY_PROFILES, POOLED_LABEL,
};

pub mod snapshot;
pub use snapshot::{
    AnalysisTensorSnapshot, AxisDescriptor, SnapshotCoordinates, SnapshotMetadata,
    SnapshotPolicies, SnapshotTensor, TensorData, TensorDtype, TensorSelection, TensorStage,
    ANALYSIS_TENSOR_SCHEMA_VERSION,
};

/// A dense `f64` tensor. Phase 1 primitives operate on the 2-D `[profile, time]` case
/// (spec §3.1's minimal representation). Phase 9 retains sensitivity/replicate axes
/// logically and flattens each bounded tile to this 2-D engine boundary; a general
/// public `S×N×P×J×T×R` storage type is still deferred.
pub type TensorF64 = Array2<f64>;

/// A dense boolean mask tensor, same shape convention as [`TensorF64`].
pub type TensorBool = Array2<bool>;

/// An arbitrary-rank `f64` tensor, used only where an axis-generic shape is
/// unavoidable (for example per-study or per-analyte metadata).
pub type TensorNd = ArrayD<f64>;

/// Opaque subject/profile identifier. Kept as a string rather than an index so that
/// provenance and diagnostics survive reordering, bucketing, or filtering.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProfileId(pub String);

/// Administration route, used to determine which derived metrics are identifiable
/// (spec §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Route {
    IntravenousBolus,
    IntravenousInfusion,
    Extravascular,
}

/// Minimal unit bookkeeping. Full unit-consistency checking (spec §11.10) is not a
/// Phase 1 deliverable; this only carries the labels through.
///
/// The three fields are opaque, caller-declared **display labels** (issue #71). They are
/// never parsed, converted or checked for dimensional validity: the caller is responsible
/// for supplying every value of a role in one consistent unit. A different label changes
/// `input_hash` but never an estimate or the `plan_hash`. Build one from user input with
/// [`UnitSpecification::new`], which applies [`validate_unit_label`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnitSpecification {
    pub concentration: String,
    pub time: String,
    pub dose: String,
}

/// Default concentration label of the direct CSV/NCA path.
pub const DEFAULT_CONCENTRATION_UNIT: &str = "ng/mL";
/// Default time label of the direct CSV/NCA path.
pub const DEFAULT_TIME_UNIT: &str = "h";
/// Default dose label of the direct CSV/NCA path.
pub const DEFAULT_DOSE_UNIT: &str = "mg";
/// Longest accepted unit label, in Unicode scalar values (`char`s) after trimming.
pub const MAX_UNIT_LABEL_CHARS: usize = 64;

impl Default for UnitSpecification {
    fn default() -> Self {
        Self {
            concentration: DEFAULT_CONCENTRATION_UNIT.to_string(),
            time: DEFAULT_TIME_UNIT.to_string(),
            dose: DEFAULT_DOSE_UNIT.to_string(),
        }
    }
}

/// Why a unit label was rejected by [`validate_unit_label`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UnitLabelError {
    /// Empty, or only whitespace, after trimming.
    Empty,
    /// Contains a control character (including a newline or tab).
    ControlCharacter,
    /// Longer than [`MAX_UNIT_LABEL_CHARS`] characters after trimming.
    TooLong { chars: usize },
}

impl std::fmt::Display for UnitLabelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Empty => write!(f, "must not be empty or whitespace-only"),
            Self::ControlCharacter => {
                write!(f, "must not contain control characters or newlines")
            }
            Self::TooLong { chars } => write!(
                f,
                "is {chars} characters long; the limit is {MAX_UNIT_LABEL_CHARS}"
            ),
        }
    }
}

impl std::error::Error for UnitLabelError {}

/// A unit label rejected for a particular role (`concentration`, `time` or `dose`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnitSpecificationError {
    pub role: &'static str,
    pub reason: UnitLabelError,
}

impl std::fmt::Display for UnitSpecificationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "invalid {} unit label: it {}. Unit labels are free text shown next to results \
             (for example `ng/mL`, `µg/L`, `h`, `day`, `mg/kg`); they are not parsed or converted",
            self.role, self.reason
        )
    }
}

impl std::error::Error for UnitSpecificationError {}

/// Validate one caller-declared unit label and return it trimmed.
///
/// The rules are deliberately minimal and predictable: leading and trailing whitespace is
/// trimmed; an empty result, any control character (newline, tab, NUL, ...) or more than
/// [`MAX_UNIT_LABEL_CHARS`] characters is rejected. Case and Unicode (such as `µ`) are
/// preserved, and the spelling is never canonicalised or checked for dimensional meaning.
pub fn validate_unit_label(label: &str) -> Result<String, UnitLabelError> {
    let trimmed = label.trim();
    if trimmed.is_empty() {
        return Err(UnitLabelError::Empty);
    }
    if trimmed.chars().any(char::is_control) {
        return Err(UnitLabelError::ControlCharacter);
    }
    let chars = trimmed.chars().count();
    if chars > MAX_UNIT_LABEL_CHARS {
        return Err(UnitLabelError::TooLong { chars });
    }
    Ok(trimmed.to_string())
}

impl UnitSpecification {
    /// Build a specification from caller-declared labels, validating each with
    /// [`validate_unit_label`]. This is the one entry point CLI and programmatic callers use.
    pub fn new(
        concentration: &str,
        time: &str,
        dose: &str,
    ) -> Result<Self, UnitSpecificationError> {
        let check = |role: &'static str, label: &str| {
            validate_unit_label(label).map_err(|reason| UnitSpecificationError { role, reason })
        };
        Ok(Self {
            concentration: check("concentration", concentration)?,
            time: check("time", time)?,
            dose: check("dose", dose)?,
        })
    }

    /// Re-run the label validation on an existing specification (defence in depth for
    /// specifications built field by field), returning the normalised copy.
    pub fn validated(&self) -> Result<Self, UnitSpecificationError> {
        Self::new(&self.concentration, &self.time, &self.dose)
    }
}

/// How the dense batch tensors are laid out in memory. Phase 1 only supports the
/// dense rectangular layout (spec §3.4 layer 1); bucketed and segmented layouts are
/// later, measurement-driven phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AxisLayout {
    DenseRectangular,
}

/// Urinary collection data for renal-clearance and recovery metrics (spec §6.6). `U`
/// is a urine-collection-interval axis, kept separate from the plasma sampling-time
/// axis `T` since urine and plasma are typically collected on different schedules.
///
/// Missing collected volume and a known-incomplete collection interval are distinct
/// quality states (spec §6.6) — represented as their own orthogonal masks, the same
/// pattern as spec §3.3's plasma observation-state masks, rather than folded into a
/// sentinel value on `volume` or `concentration`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UrineCollectionData {
    pub concentration: TensorF64,
    pub volume: TensorF64,
    /// `false` where the collected volume for that interval was not recorded/known.
    pub volume_known: TensorBool,
    /// `false` where that interval's collection is known to be incomplete.
    pub interval_complete: TensorBool,
}

/// Per-batch metadata that is not itself a `[profile, time]` tensor (spec §11.2).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchMetadata {
    pub profile_ids: Vec<ProfileId>,
    pub dose: TensorF64,
    pub route: Vec<Route>,
    pub infusion_duration: Option<TensorF64>,
    /// Per profile, the dosing-interval duration `tau` measured from that profile's
    /// own time origin (spec §6.5's AUCtau upper boundary) — reused as-is by
    /// `AUCtau`'s `[profile, 1]` upper-bound input to the existing partial-AUC
    /// machinery (spec §5.6). Not yet given any other interpretation.
    pub interval_bounds: Option<TensorF64>,
    /// Urinary collection data, batch-wide (spec §6.6). `None` when no profile in the
    /// batch has urine data.
    pub urine: Option<UrineCollectionData>,
    /// Explicit join from a steady-state profile row to its matching first-dose
    /// profile row, for the accumulation ratio `R_acc,AUC` (spec §6.5). `None` at
    /// index `i`, or a batch-wide `None`, means profile `i` has no matched first-dose
    /// profile to compare against. Deliberately explicit rather than an assumed
    /// row-order convention — spec §6.5: "Dose, analyte, and occasion matching are
    /// explicit tensor joins or gathers, not an assumption that profile rows happen
    /// to appear in the correct order."
    pub first_dose_profile_index: Option<Vec<Option<usize>>>,
    pub units: UnitSpecification,
}

/// The shared engine input contract (spec §11.2). `observed`, `blq`, `missing`, and
/// `excluded` are the orthogonal observation-state masks of spec §3.3 — deliberately
/// separate tensors rather than encoded sentinel values, so censoring and missingness
/// keep distinct likelihood/handling meaning.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BatchInput {
    pub concentration: TensorF64,
    pub actual_time: TensorF64,
    pub nominal_time: Option<TensorF64>,
    /// Dense-layout padding, distinct from a scheduled sample that is genuinely
    /// missing (spec §3.3). Structural cells never enter any scientific reduction.
    pub structural: TensorBool,
    pub observed: TensorBool,
    pub blq: TensorBool,
    pub missing: TensorBool,
    pub excluded: TensorBool,
    pub lloq: Option<TensorF64>,
    pub layout: AxisLayout,
    pub metadata: BatchMetadata,
}

/// Named NCA outputs (spec §6). This enumerates the metric vocabulary the spec has
/// already fully defined; it carries no computation of its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MetricId {
    Cmax,
    Tmax,
    Cmin,
    Tmin,
    Clast,
    Tlast,
    C0,
    Tlag,
    AucLast,
    AucPartial,
    AucTau,
    AumcLast,
    LambdaZ,
    HalfLife,
    AucInfObs,
    AucInfPred,
    PctAucExtrapolated,
    AumcInfObs,
    AumcInfPred,
    TerminalSpan,
    NumberTerminalHalfLives,
    Cl,
    Vz,
    ClOverF,
    VzOverF,
    MrtInf,
    Vss,
    MrtSystem,
    Cavgss,
    FluctuationPct,
    SwingPct,
    PeakTroughRatio,
    RaccAuc,
    AmountExcreted,
    FractionExcreted,
    RenalClearance,
    CmaxDoseNormalized,
    AucLastDoseNormalized,
}

/// Result status for a single metric on a single profile. Distinguishing "not
/// requested," "not computed because unsupported for this route/design," and
/// "computed" keeps silent gaps out of the output (spec §11.11, §17 risk register).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResultStatus {
    Ok,
    NotIdentifiable,
    InsufficientData,
    Failed,
}

/// Quality flags (spec §11.11). `ModelAssistedEstimate` and
/// `MultipleImputationEstimate` are load-bearing: per CLAUDE.md's non-negotiable
/// constraints, a model-assisted or imputed value must never be silently blended into
/// a plain observed-only result, and these flags are how a consumer tells them apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QualityFlag {
    NonIncreasingActualTime,
    DuplicateTimeResolved,
    NoQuantifiableObservation,
    MissingSegmentBridged,
    MissingSegmentNotBridged,
    BlqSubstituted,
    BlqCensoredLikelihood,
    TerminalInsufficientPoints,
    TerminalNonDescending,
    TerminalLowAdjustedR2,
    TerminalHighExtrapolation,
    TerminalNonConverged,
    LikelihoodSeparation,
    LikelihoodBoundaryLimited,
    InsufficientQuantifiableInformation,
    ModelAssistedEstimate,
    MultipleImputationEstimate,
    PartialImputationReplicates,
    RouteMetricNotIdentifiable,
    /// IV-bolus profile whose first usable sample is after the dose time: the area from
    /// the dose time to that sample was added using a log-linear back-extrapolated `C0`
    /// (spec §5.8). The value is an extrapolation, not an observed-only integral.
    C0BackExtrapolated,
    /// IV-bolus profile whose first usable sample is after the dose time and whose
    /// leading area was *not* added (policy `none`, or `C0` not estimable). AUC/AUMC-derived
    /// metrics omit that area and are biased low (CL/Vz/Vss biased high).
    LeadingAreaMissing,
    UrineCollectionIncomplete,
    PostHocOutlierExclusion,
    Type1ErrorUncalibrated,
    MorphologicalPeakInterpolated,
    MorphologicalSecondaryExtremumConfirmed,
    MorphologicalSpikeRejectedAsNoise,
    MorphologicalInflectionConfirmed,
    MorphologicalVariableLagDetected,
    MorphologicalPlateauDetected,
}

/// Per-profile outcome of the IV-bolus leading-area (dose time → first sample) rule
/// (spec §5.8). `NotApplicable` covers every non-IV-bolus profile and every IV-bolus
/// profile whose first usable sample is at or before the dose time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LeadingAreaStatus {
    NotApplicable,
    BackExtrapolated,
    Missing,
}

/// Scientific estimand represented by a result row.  This field is deliberately
/// redundant with the load-bearing model-assisted quality flags: consumers should
/// not have to infer the estimand from a numeric value or from row ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Estimand {
    ObservedOnly,
    ModelAssisted,
    MultipleImputation,
}

/// Conventional missingness/BLQ transformations applied before metric evaluation.
/// Counts are per profile and are repeated on each metric result so a row remains
/// self-describing after filtering or serialization (spec §8.3, §11.11).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ObservationProvenance {
    pub structural_cells: usize,
    pub missing_cells: usize,
    pub excluded_cells: usize,
    pub blq_cells: usize,
    pub blq_substituted_cells: usize,
    pub blq_excluded_cells: usize,
    pub bridged_gaps: usize,
    pub unbridged_gaps: usize,
}

/// Where a metric value came from, for provenance/diagnostics (spec §11.11, §13.7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricProvenance {
    pub engine: String,
    pub backend: String,
    /// SHA-256 of the execution plan (metrics and policies). Identifies the calculation
    /// specification only; it does not cover the input data (see `input_hash`).
    pub plan_hash: Option<String>,
    /// SHA-256 of the engine input batch before any policy is applied (concentrations,
    /// actual and nominal times, quantification limits, observation-state masks, and
    /// profile metadata). The same data give the same hash from the CLI and the R interface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_hash: Option<String>,
    /// Present when conventional observation-state policies were applied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub observations: Option<ObservationProvenance>,
    /// Present only for likelihood- or imputation-assisted output variants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelProvenance>,
    /// Present only for pooled multiple-imputation output variants.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub imputation: Option<ImputationProvenance>,
}

/// Fitted-model and optimization provenance repeated on each model-assisted metric
/// row so filtered CSV/JSON/R output remains self-describing (spec §8.3, §13.7).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelProvenance {
    pub model: String,
    pub censoring_assumption: String,
    pub selection_criterion: String,
    pub selected_start_index: Option<usize>,
    pub observed_cells: usize,
    pub censored_cells: usize,
    pub converged: bool,
    pub iterations: usize,
    pub projected_gradient_norm: Option<f64>,
    pub boundary_limited: bool,
    pub separation: bool,
    pub insufficient_quantifiable_information: bool,
    pub sigma: Option<f64>,
    pub log_likelihood: Option<f64>,
    pub criterion_value: Option<f64>,
}

/// Reproducibility, model-assumption, retained-axis, and uncertainty provenance for
/// one pooled multiple-imputation result (spec §8.3, §8.8-§8.9).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ImputationProvenance {
    pub model: String,
    pub missingness_assumption: String,
    pub censoring_assumption: String,
    pub seed: u64,
    pub replicates_requested: usize,
    pub replicates_used: usize,
    pub replicate_tile_size: usize,
    pub sensitivity_shift_log: f64,
    pub sensitivity_index: usize,
    pub imputed_missing_cells: usize,
    pub imputed_blq_cells: usize,
    pub fitted_occasions: usize,
    pub optimizer_converged: bool,
    pub optimizer_boundary_limited: bool,
    pub optimizer_separation: bool,
    /// Sample variance of the retained replicate estimates. This is intentionally not
    /// called a full inferential or Rubin variance when no complete-data `U_r` exists.
    pub between_imputation_variance: Option<f64>,
    pub between_imputation_sd: Option<f64>,
    pub within_imputation_variance: Option<f64>,
    pub total_variance: Option<f64>,
    pub uncertainty_kind: String,
}

/// Variance design for a scheduled-occasion composite sparse AUC (spec §9.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SparseVarianceDesign {
    /// Different, independent subjects may contribute at each occasion; uses
    /// `sum(w_t^2 s_t^2 / n_t)`.
    IndependentOccasions,
    /// The same subjects contribute complete curves; uses `w' Sigma_mean w`.
    RepeatedSubjectsCompleteCase,
}

/// One metric result for one profile.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricResult {
    pub metric: MetricId,
    pub estimand: Estimand,
    pub value: Option<f64>,
    pub unit: String,
    pub status: ResultStatus,
    pub flags: Vec<QualityFlag>,
    pub provenance: MetricProvenance,
}

/// Scale on which outlier screening statistics (Tiers 1-3) are computed. A run-level
/// setting, not a per-rule one: every active `PointOutlierRule` is evaluated on whichever
/// scale is selected.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum OutlierScale {
    /// Screen raw concentration/metric values directly.
    #[default]
    Identity,
    /// Screen `ln(value)`. A non-positive value (true zero, or a BLQ point not already
    /// excluded upstream) cannot be logged and is therefore excluded from that screening
    /// run's fence-fitting and can never be flagged by it, rather than corrupting the
    /// log-scale statistics.
    Log,
}

/// Classifies whether a metric's cohort summary/bias-sensitivity is conventionally computed
/// as a geometric mean (log scale, most exposure metrics) or an arithmetic mean (linear
/// scale, e.g. Tmax).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MeanKind {
    Geometric,
    Arithmetic,
}

/// Standard NCA/BE convention: exposure metrics (AUC, Cmax, lambda_z, Clast, ...) are
/// summarized geometrically; Tmax is summarized arithmetically (it is conventionally
/// reported non-parametrically/arithmetically rather than log-transformed).
pub fn default_mean_kind_for_metric(metric: MetricId) -> MeanKind {
    match metric {
        MetricId::Tmax => MeanKind::Arithmetic,
        _ => MeanKind::Geometric,
    }
}

/// Point-level statistical outlier detection rules evaluated per timepoint / occasion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PointOutlierRule {
    /// Studentized standard deviation distance from the timepoint mean: |c - mean| > threshold * std.
    ZScore { threshold: f64 },
    /// Median Absolute Deviation distance: |c - median| > threshold * 1.4826 * MAD.
    RobustMad { threshold: f64 },
    /// Tukey interquartile range fences: c < Q1 - multiplier*IQR or c > Q3 + multiplier*IQR.
    TukeyIqr { multiplier: f64 },
    /// Dixon's Q test for extreme single-endpoint detection (for N in 3..=30).
    DixonsQ { alpha: f64 },
    /// Grubbs' test for maximum studentized residual outlier.
    Grubbs { alpha: f64 },
    /// Local kinetic acceleration / second-difference violation.
    KineticCurvature { max_curvature: f64 },
}

/// Detailed trigger record for a specific observation point.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PointRuleTrigger {
    pub profile_index: usize,
    pub profile_id: ProfileId,
    pub time_index: usize,
    pub actual_time: f64,
    pub concentration: f64,
    pub rule: String,
    pub test_statistic: f64,
    pub threshold: f64,
}

/// Complete report of observation-level outlier screening across a batch.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ObservationOutlierReport {
    /// Boolean mask indicating points flagged by observation-level rules: `[profile, time]`.
    pub flagged_mask: TensorBool,
    /// Point-level test statistics / normalized scores: `[profile, time]`.
    pub test_statistics: TensorF64,
    /// Number of flagged observations per profile: `[profile]`.
    pub flags_per_profile: Vec<usize>,
    /// Structured list of rule triggers with context.
    pub triggers: Vec<PointRuleTrigger>,
}

/// Trajectory-level Mahalanobis and leverage report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrajectoryOutlierReport {
    /// Mahalanobis distance per profile against batch trajectory mean: `[profile]`.
    pub mahalanobis_distance: Vec<f64>,
    /// Flags indicating profiles exceeding threshold quantile.
    pub flagged_profiles: Vec<bool>,
    /// Leave-one-timepoint-out (LOTO) max absolute AUC swing per profile: `[profile]`.
    pub max_loto_auc_swing: Vec<f64>,
}

/// Detailed trigger record for a scalar metric outlier.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MetricOutlierTrigger {
    pub profile_index: usize,
    pub profile_id: ProfileId,
    pub metric: MetricId,
    pub value: f64,
    pub rule: String,
    pub test_statistic: f64,
    pub threshold: f64,
}

/// Report of scalar metric-level outlier screening across subjects.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricOutlierReport {
    pub metric: MetricId,
    pub outlier_indices: Vec<usize>,
    pub triggers: Vec<MetricOutlierTrigger>,
    pub clean_mean: f64,
    pub clean_sd: f64,
}

/// Report of within-subject crossover delta exposure outlier screening (dAUC, dCmax).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossoverDeltaOutlierReport {
    pub metric: MetricId,
    pub flagged_subjects: Vec<usize>,
    pub subject_deltas: Vec<f64>,
    pub sequence_mean_deltas: Vec<f64>,
    pub bivariate_mahalanobis_distances: Option<Vec<f64>>,
    pub triggers: Vec<MetricOutlierTrigger>,
}

/// Point-level sensitivity derivatives and Leave-One-Timepoint-Out (LOTO) leverage report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricSensitivityReport {
    pub metric: MetricId,
    /// Analytical derivatives w.r.t. concentrations: `[profile, time]` d(Metric)/d(C_it).
    pub point_derivatives: TensorF64,
    /// Exact Leave-One-Timepoint-Out delta impacts: `[profile, time]` Metric - Metric^(-t).
    pub loto_delta_impacts: TensorF64,
    /// Time index with maximum absolute leverage per profile: `[profile]`.
    pub max_leverage_time_indices: Vec<usize>,
}

/// Design-independent cohort bias-sensitivity report: how much each individual observation
/// moves the reported cohort summary (geometric or arithmetic mean, per [`MeanKind`]) of a
/// metric. Unlike [`DecisionSensitivityReport`], this requires no crossover design or
/// treatment contrast and applies to any batch, including a single-arm cohort.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CohortMeanSensitivityReport {
    pub metric: MetricId,
    pub mean_kind: MeanKind,
    /// Cohort geometric or arithmetic mean of the metric, per `mean_kind`.
    pub cohort_mean: f64,
    /// d(cohort mean)/d(C_{p,t}): `[profile, time]`.
    pub d_mean_d_conc: TensorF64,
    /// Top influential observations by `|d_mean_d_conc|`. `d_ci_width_d_conc` on each entry
    /// is always `0.0` here — there is no paired contrast/SE without a study design.
    pub top_influential_samples: Vec<SampleInfluenceEntry>,
}

/// Standard clinical bioequivalence / comparative bioavailability study designs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrossoverDesignType {
    /// Standard 2x2 crossover (2 sequences: RT, TR; 2 periods).
    TwoByTwo,
    /// Replicated 2x4 crossover (2 sequences: RTRT, TRTR; 4 periods) or 2x3.
    ReplicatedTwoByFour,
    /// 4x4 Williams design for 4 treatments.
    WilliamsFourByFour,
    /// Parallel two-arm design (Reference vs Test).
    Parallel,
    /// Arbitrary user-declared design (any number of sequences/periods/treatments),
    /// described by a [`CustomCrossoverDesign`] and analyzed by the general
    /// fixed-effects crossover ANOVA engine rather than a closed-form formula.
    Custom,
}

/// Crossover study layout specifying sequence, period, and treatment mappings.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossoverDesignSpec {
    pub design_type: CrossoverDesignType,
    /// Sequences (e.g. `["RT", "TR"]`).
    pub sequences: Vec<String>,
    /// Subject sequence assignment index (length `N_subjects`).
    pub subject_sequence: Vec<usize>,
    /// Period index for each profile (length `N_profiles`).
    pub profile_period: Vec<usize>,
    /// Treatment label ("R" or "T") for each profile (length `N_profiles`).
    pub profile_treatment: Vec<String>,
    /// Subject index for each profile row (length `N_profiles`).
    pub profile_subject: Vec<usize>,
}

/// One declared sequence (period-ordered treatment codes) in a [`CustomCrossoverDesign`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomDesignSequence {
    pub name: String,
    /// Treatment code assigned to each period, in period order.
    pub treatments: Vec<String>,
}

/// A user-declared crossover/comparative-bioavailability design: arbitrary treatment
/// codes, an explicit reference treatment, and any number of sequences/periods.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomCrossoverDesign {
    pub name: String,
    pub treatments: Vec<String>,
    pub reference_treatment: String,
    pub sequences: Vec<CustomDesignSequence>,
}

/// Bioequivalence regulatory decision limits and significance level.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BioequivalenceCriteria {
    pub lower_limit: f64,
    pub upper_limit: f64,
    pub alpha: f64,
    /// Two-sided significance level for the conventional (rBA-style)
    /// difference-from-zero test, independent of `alpha`'s TOST role.
    pub rba_alpha: f64,
}

impl Default for BioequivalenceCriteria {
    fn default() -> Self {
        Self {
            lower_limit: 0.80,
            upper_limit: 1.25,
            alpha: 0.05,
            rba_alpha: 0.05,
        }
    }
}

/// Bioequivalence summary for a single pharmacokinetic metric.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioequivalenceSummary {
    pub metric: MetricId,
    pub geometric_mean_ratio: f64,
    pub log_difference: f64,
    pub se_log_difference: f64,
    pub ci_lower: f64,
    pub ci_upper: f64,
    pub intra_subject_cv: f64,
    pub total_error_variance: f64,
    pub is_be_regulatory: bool,
    pub rsabe_applicable: bool,
    pub rsabe_passed: Option<bool>,
    pub p_value_tost: f64,
    pub degrees_of_freedom: usize,
    /// Treatment code used as the reference in this comparison.
    pub reference_treatment: String,
    /// Treatment code being compared against the reference.
    pub test_treatment: String,
    /// Two-sided significance level used for `rba_ci_lower`/`rba_ci_upper` below.
    ///
    /// This and the four fields following it are presentation-boundary values, not raw
    /// engine output: both bioequivalence engines populate them with inert placeholders
    /// (0.0 / false) when constructing a `BioequivalenceSummary`, and
    /// `opnca_io::stats::augment_with_difference_test` fills in the real values from
    /// `log_difference`/`se_log_difference`/`degrees_of_freedom` afterward — mirroring
    /// this project's existing pattern of computing masks/statistics in the engine and
    /// gathering them into presentation fields only at the CLI/R boundary. Any caller
    /// invoking an engine's `evaluate_*` function directly (as the differential tests
    /// do) must call that augmentation step before trusting these five fields.
    pub rba_alpha: f64,
    /// Lower bound of the conventional (rBA-style) two-sided difference-from-zero CI
    /// on the ratio scale, at `BioequivalenceCriteria.rba_alpha`.
    pub rba_ci_lower: f64,
    /// Upper bound of the conventional (rBA-style) two-sided difference-from-zero CI.
    pub rba_ci_upper: f64,
    /// Two-sided p-value for H0: log_difference = 0 (ordinary difference test, not TOST).
    pub p_value_difference: f64,
    /// Whether `p_value_difference < rba_alpha`.
    pub is_significantly_different: bool,
}

/// Joint multivariate bioequivalence summary across AUC and Cmax.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JointBioequivalenceSummary {
    pub joint_passed: bool,
    pub auc_summary: BioequivalenceSummary,
    pub cmax_summary: BioequivalenceSummary,
    pub correlation_auc_cmax: f64,
    pub hotelling_f_stat: f64,
    pub joint_p_value: f64,
}

/// Empirical wild-bootstrap bioequivalence result.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BootstrapBioequivalenceSummary {
    pub gmr_mean: f64,
    pub gmr_median: f64,
    pub bootstrap_ci_lower: f64,
    pub bootstrap_ci_upper: f64,
    pub bootstrap_passed: bool,
    pub n_replicates: usize,
}

/// Individual observation sensitivity and decision influence entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SampleInfluenceEntry {
    pub profile_index: usize,
    pub profile_id: ProfileId,
    pub time_index: usize,
    pub actual_time: f64,
    pub concentration: f64,
    pub d_gmr_d_conc: f64,
    pub d_ci_width_d_conc: f64,
    pub leverage_score: f64,
}

/// Complete decision-level sensitivity report mapping sample leverage on BE outcome.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DecisionSensitivityReport {
    pub metric: MetricId,
    pub d_gmr_d_conc: TensorF64,
    pub d_ci_width_d_conc: TensorF64,
    pub top_influential_samples: Vec<SampleInfluenceEntry>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn batch_input_round_trips_through_serde_json() {
        let batch = BatchInput {
            concentration: array![[1.0, 2.0], [3.0, 4.0]],
            actual_time: array![[0.0, 1.0], [0.0, 1.0]],
            nominal_time: None,
            structural: array![[false, false], [false, true]],
            observed: array![[true, true], [true, false]],
            blq: array![[false, false], [false, false]],
            missing: array![[false, false], [false, true]],
            excluded: array![[false, false], [false, false]],
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("A".into()), ProfileId("B".into())],
                dose: array![[100.0], [100.0]],
                route: vec![Route::Extravascular, Route::Extravascular],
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
        };

        let json = serde_json::to_string(&batch).expect("BatchInput must serialize");
        let round_tripped: BatchInput =
            serde_json::from_str(&json).expect("BatchInput must deserialize");
        assert_eq!(round_tripped.concentration, batch.concentration);
        assert_eq!(
            round_tripped.metadata.profile_ids,
            batch.metadata.profile_ids
        );
    }

    #[test]
    fn unit_specification_default_is_the_historical_labels() {
        let d = UnitSpecification::default();
        assert_eq!(
            (d.concentration.as_str(), d.time.as_str(), d.dose.as_str()),
            ("ng/mL", "h", "mg")
        );
        // The serde shape is pinned: `input_hash` hashes it.
        assert_eq!(
            serde_json::to_string(&d).unwrap(),
            r#"{"concentration":"ng/mL","time":"h","dose":"mg"}"#
        );
    }

    #[test]
    fn unit_label_is_trimmed_and_keeps_case_and_unicode() {
        assert_eq!(validate_unit_label("  µg/L \t").as_deref(), Ok("µg/L"));
        assert_eq!(validate_unit_label("Day").as_deref(), Ok("Day"));
        assert_eq!(validate_unit_label("nmol/L").as_deref(), Ok("nmol/L"));
        // No canonicalisation: odd spellings pass through untouched.
        assert_eq!(validate_unit_label("MG/kg").as_deref(), Ok("MG/kg"));
        assert_eq!(validate_unit_label("ng / mL").as_deref(), Ok("ng / mL"));
    }

    #[test]
    fn unit_label_rejects_empty_control_and_overlong() {
        assert_eq!(validate_unit_label(""), Err(UnitLabelError::Empty));
        assert_eq!(validate_unit_label(" \t "), Err(UnitLabelError::Empty));
        assert_eq!(
            validate_unit_label("mg\nL"),
            Err(UnitLabelError::ControlCharacter)
        );
        assert_eq!(
            validate_unit_label("m\u{0}g"),
            Err(UnitLabelError::ControlCharacter)
        );
        assert_eq!(
            validate_unit_label("a\tb"),
            Err(UnitLabelError::ControlCharacter)
        );
        // The limit counts characters, not bytes, and applies after trimming.
        let at_limit = "µ".repeat(MAX_UNIT_LABEL_CHARS);
        assert!(validate_unit_label(&at_limit).is_ok());
        assert_eq!(
            validate_unit_label(&format!(" {at_limit} ")).as_deref(),
            Ok(at_limit.as_str())
        );
        let over = "µ".repeat(MAX_UNIT_LABEL_CHARS + 1);
        assert_eq!(
            validate_unit_label(&over),
            Err(UnitLabelError::TooLong {
                chars: MAX_UNIT_LABEL_CHARS + 1
            })
        );
    }

    #[test]
    fn unit_specification_new_names_the_failing_role() {
        let ok = UnitSpecification::new(" nmol/L ", "day", "µg/kg").unwrap();
        assert_eq!(ok.concentration, "nmol/L");
        assert_eq!(ok.dose, "µg/kg");
        for (args, role) in [
            (("", "h", "mg"), "concentration"),
            (("ng/mL", "  ", "mg"), "time"),
            (("ng/mL", "h", "m\ng"), "dose"),
        ] {
            let err = UnitSpecification::new(args.0, args.1, args.2).unwrap_err();
            assert_eq!(err.role, role);
            assert!(err.to_string().contains(role), "{err}");
        }
        // `validated` re-checks a field-by-field specification.
        let bad = UnitSpecification {
            concentration: String::new(),
            time: "h".into(),
            dose: "mg".into(),
        };
        assert_eq!(bad.validated().unwrap_err().role, "concentration");
    }
}
