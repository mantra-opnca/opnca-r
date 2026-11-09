//! Comparison strata for group-aware outlier screening (issue #72).
//!
//! A [`StratumMap`] assigns every profile of a batch to one comparison stratum. The
//! cohort-relative outlier tiers (Tier 1 point fences, Tier 2 trajectory shape, Tier 3
//! scalar metric fences, Tier 5 cohort-mean sensitivity) are then fitted independently
//! within each stratum. Tier 4 (leave-one-timepoint-out) and the within-profile kinetic
//! curvature rule have no comparator group, so strata never change them.
//!
//! Strata are comparison metadata, not part of a [`BatchInput`]: they never enter
//! `RawColumns`, `BatchMetadata`, `input_hash` or `plan_hash`, and never change an NCA
//! estimate. A pooled screen is the one-stratum map [`StratumMap::pooled`].
//!
//! Every stratified report keeps **global** profile indices and ids (the position and id in
//! the full batch), so exclusion actions stay keyed to stable profile identity.

use ndarray::Axis;
use serde::{Deserialize, Serialize};

use crate::{
    BatchInput, BatchMetadata, MeanKind, MetricId, MetricOutlierTrigger, ObservationOutlierReport,
    SampleInfluenceEntry, TensorF64, TrajectoryOutlierReport, UrineCollectionData,
};

/// Fewest profiles a stratum needs for the Tier 2 trajectory screen (mean trajectory plus a
/// covariance over the stratum's own profiles). A smaller stratum is reported as
/// [`StratumStatus::InsufficientProfiles`], never silently pooled.
pub const MIN_TRAJECTORY_PROFILES: usize = 3;

/// Fewest profiles a stratum needs for the Tier 5 cohort-mean sensitivity.
pub const MIN_COHORT_SENSITIVITY_PROFILES: usize = 2;

/// Label of the single stratum of a pooled (ungrouped) screen.
pub const POOLED_LABEL: &str = "(pooled)";

/// Assignment of every profile of a batch to a comparison stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StratumMap {
    /// Grouping columns that define the strata, in tuple order. Empty for a pooled screen.
    pub columns: Vec<String>,
    /// `[stratum][column]` group values; `None` is a missing group value, which is its own
    /// stratum level (as in `opnca_io::grouping`).
    pub keys: Vec<Vec<Option<String>>>,
    /// Display label of each stratum, for example `DOSE=10`.
    pub labels: Vec<String>,
    /// `[profile]` index of the stratum the profile belongs to.
    pub profile_stratum: Vec<usize>,
}

impl StratumMap {
    /// The single stratum that contains every profile: an ordinary pooled screen.
    pub fn pooled(n_profiles: usize) -> Self {
        Self {
            columns: Vec::new(),
            keys: vec![Vec::new()],
            labels: vec![POOLED_LABEL.to_string()],
            profile_stratum: vec![0; n_profiles],
        }
    }

    /// Builds a map, checking that the parts agree: one key and label per stratum, every
    /// profile assigned to an existing stratum, and no stratum empty.
    pub fn new(
        columns: Vec<String>,
        keys: Vec<Vec<Option<String>>>,
        labels: Vec<String>,
        profile_stratum: Vec<usize>,
    ) -> Result<Self, String> {
        let n = labels.len();
        if n == 0 {
            return Err("a stratum map needs at least one stratum".into());
        }
        if keys.len() != n {
            return Err(format!(
                "stratum map has {n} labels but {} keys",
                keys.len()
            ));
        }
        if let Some(bad) = keys.iter().find(|k| k.len() != columns.len()) {
            return Err(format!(
                "a stratum key has {} values for {} grouping columns",
                bad.len(),
                columns.len()
            ));
        }
        let mut counts = vec![0usize; n];
        for (p, &s) in profile_stratum.iter().enumerate() {
            if s >= n {
                return Err(format!("profile {p} is assigned to missing stratum {s}"));
            }
            counts[s] += 1;
        }
        if let Some(s) = counts.iter().position(|&c| c == 0) {
            return Err(format!("stratum {s} has no profiles"));
        }
        Ok(Self {
            columns,
            keys,
            labels,
            profile_stratum,
        })
    }

    pub fn n_strata(&self) -> usize {
        self.labels.len()
    }

    pub fn n_profiles(&self) -> usize {
        self.profile_stratum.len()
    }

    /// `true` for the one-stratum map of an ungrouped screen.
    pub fn is_pooled(&self) -> bool {
        self.columns.is_empty()
    }

    /// Profile indices of stratum `s`, ascending.
    pub fn members(&self, s: usize) -> Vec<usize> {
        self.profile_stratum
            .iter()
            .enumerate()
            .filter(|(_, &ps)| ps == s)
            .map(|(p, _)| p)
            .collect()
    }

    /// Number of profiles in each stratum.
    pub fn sizes(&self) -> Vec<usize> {
        let mut sizes = vec![0usize; self.n_strata()];
        for &s in &self.profile_stratum {
            sizes[s] += 1;
        }
        sizes
    }

    /// Errors unless the map covers exactly `n_profiles` profiles.
    pub fn check_batch(&self, n_profiles: usize) -> Result<(), String> {
        if self.n_profiles() != n_profiles {
            return Err(format!(
                "stratum map covers {} profiles but the batch has {n_profiles}",
                self.n_profiles()
            ));
        }
        Ok(())
    }
}

/// Whether a cohort-relative tier could be fitted in a stratum.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StratumStatus {
    /// The tier was fitted in this stratum.
    Computed,
    /// The stratum has fewer profiles than the tier needs, so it was skipped. Its profiles
    /// are not compared against another stratum.
    InsufficientProfiles {
        n_profiles: usize,
        min_profiles: usize,
    },
    /// Tier 5 only: a profile in the stratum has no finite exposure value, or (for a
    /// geometric mean) a non-positive one, so the stratum's cohort summary is undefined.
    ExposureNotQuantifiable,
}

impl StratumStatus {
    /// `true` when the tier was fitted.
    pub fn is_computed(&self) -> bool {
        matches!(self, StratumStatus::Computed)
    }

    /// Short stable machine-readable name.
    pub fn name(&self) -> &'static str {
        match self {
            StratumStatus::Computed => "computed",
            StratumStatus::InsufficientProfiles { .. } => "insufficient_profiles",
            StratumStatus::ExposureNotQuantifiable => "exposure_not_quantifiable",
        }
    }

    /// One-line explanation for tables and messages.
    pub fn describe(&self) -> String {
        match self {
            StratumStatus::Computed => "computed".to_string(),
            StratumStatus::InsufficientProfiles {
                n_profiles,
                min_profiles,
            } => format!("skipped: {n_profiles} profile(s), needs at least {min_profiles}"),
            StratumStatus::ExposureNotQuantifiable => {
                "skipped: a profile has no finite, positive exposure value".to_string()
            }
        }
    }
}

/// Tier 1 coverage of one stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObservationStratumSummary {
    pub stratum: usize,
    pub n_profiles: usize,
    /// Largest number of usable, screenable points the stratum has at any one sampling
    /// occasion. Each rule needs a minimum per occasion (Z-score and MAD 2, Grubbs 3, Dixon
    /// 3 to 30, Tukey IQR 4); an occasion below it is skipped for that rule. A stratum whose
    /// largest cohort is below a rule's minimum could not be screened by that rule at all.
    pub max_occasion_cohort: usize,
}

/// Tier 1 result with per-stratum coverage. `report` is batch-shaped (`[profile, time]`
/// tensors, global profile indices).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedObservationReport {
    pub report: ObservationOutlierReport,
    pub strata: Vec<ObservationStratumSummary>,
}

/// Tier 2 outcome for one stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrajectoryStratumSummary {
    pub stratum: usize,
    pub n_profiles: usize,
    pub status: StratumStatus,
    /// Mahalanobis-distance flag cutoff of the stratum (`None` when skipped).
    pub cutoff: Option<f64>,
}

/// Tier 2 result. In `report`, a profile of a skipped stratum has a `NaN` Mahalanobis
/// distance and is not flagged; `max_loto_auc_swing` is per profile and is always filled.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedTrajectoryReport {
    pub report: TrajectoryOutlierReport,
    pub strata: Vec<TrajectoryStratumSummary>,
}

/// Tier 3 cohort statistics of one stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MetricStratumSummary {
    pub stratum: usize,
    pub n_profiles: usize,
    /// Mean and sample SD of the stratum's screened values (on `ln` under the log scale).
    pub clean_mean: f64,
    pub clean_sd: f64,
}

/// Tier 3 result for one metric: flagged profiles by global index, plus each stratum's
/// own mean and SD.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedMetricOutlierReport {
    pub metric: MetricId,
    pub outlier_indices: Vec<usize>,
    pub triggers: Vec<MetricOutlierTrigger>,
    pub strata: Vec<MetricStratumSummary>,
}

/// Tier 5 outcome for one stratum.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortMeanStratumSummary {
    pub stratum: usize,
    pub n_profiles: usize,
    pub status: StratumStatus,
    /// The stratum's geometric or arithmetic mean (`None` when skipped).
    pub cohort_mean: Option<f64>,
}

/// Tier 5 result for one metric. `d_mean_d_conc` is `[profile, time]` (global profile
/// index) and is zero for profiles of a skipped stratum. `top_influential_samples` holds up
/// to 20 entries **per computed stratum**, strata in order, each sorted by leverage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StratifiedCohortMeanReport {
    pub metric: MetricId,
    pub mean_kind: MeanKind,
    pub d_mean_d_conc: TensorF64,
    pub top_influential_samples: Vec<SampleInfluenceEntry>,
    pub strata: Vec<CohortMeanStratumSummary>,
}

impl BatchInput {
    /// Indices of profiles that have sampled cells, every one of them excluded. Such a profile
    /// has no data to analyse and no dose or route that any cell reads.
    pub fn fully_excluded_profiles(&self) -> Vec<usize> {
        (0..self.excluded.nrows())
            .filter(|&i| {
                let mut sampled = 0usize;
                let mut excluded = 0usize;
                for t in 0..self.excluded.ncols() {
                    if !self.structural[[i, t]] {
                        sampled += 1;
                        excluded += usize::from(self.excluded[[i, t]]);
                    }
                }
                sampled > 0 && excluded == sampled
            })
            .collect()
    }

    /// The batch without its fully excluded profiles, and the skipped profiles' indices into
    /// the original batch. A cohort-relative screen (outliers, morphometry) must not count a
    /// profile that contributes no data in its cohort denominator, and must not fail on its
    /// absent metric. With nothing to skip the batch is returned as is.
    pub fn without_fully_excluded_profiles(&self) -> (BatchInput, Vec<usize>) {
        let skipped = self.fully_excluded_profiles();
        if skipped.is_empty() {
            return (self.clone(), skipped);
        }
        let kept: Vec<usize> = (0..self.excluded.nrows())
            .filter(|i| !skipped.contains(i))
            .collect();
        (self.select_profiles(&kept), skipped)
    }

    /// The sub-batch made of `profiles' (global indices, in the order given), with every
    /// per-profile tensor and metadata field restricted to those rows.
    ///
    /// Data plumbing only: it carries the observation-state masks along unchanged, so a
    /// cohort-relative screen run on the sub-batch sees exactly the cells the full batch has
    /// for those profiles. A `first_dose_profile_index` entry that points outside the
    /// selection becomes `None`.
    pub fn select_profiles(&self, profiles: &[usize]) -> BatchInput {
        let rows = |t: &TensorF64| t.select(Axis(0), profiles);
        let urine = self.metadata.urine.as_ref().map(|u| UrineCollectionData {
            concentration: u.concentration.select(Axis(0), profiles),
            volume: u.volume.select(Axis(0), profiles),
            volume_known: u.volume_known.select(Axis(0), profiles),
            interval_complete: u.interval_complete.select(Axis(0), profiles),
        });
        let first_dose = self.metadata.first_dose_profile_index.as_ref().map(|fd| {
            profiles
                .iter()
                .map(|&p| fd[p].and_then(|j| profiles.iter().position(|&selected| selected == j)))
                .collect()
        });
        BatchInput {
            concentration: rows(&self.concentration),
            actual_time: rows(&self.actual_time),
            nominal_time: self.nominal_time.as_ref().map(rows),
            structural: self.structural.select(Axis(0), profiles),
            observed: self.observed.select(Axis(0), profiles),
            blq: self.blq.select(Axis(0), profiles),
            missing: self.missing.select(Axis(0), profiles),
            excluded: self.excluded.select(Axis(0), profiles),
            lloq: self.lloq.as_ref().map(rows),
            layout: self.layout,
            metadata: BatchMetadata {
                profile_ids: profiles
                    .iter()
                    .map(|&p| self.metadata.profile_ids[p].clone())
                    .collect(),
                dose: rows(&self.metadata.dose),
                route: profiles.iter().map(|&p| self.metadata.route[p]).collect(),
                infusion_duration: self.metadata.infusion_duration.as_ref().map(rows),
                interval_bounds: self.metadata.interval_bounds.as_ref().map(rows),
                urine,
                first_dose_profile_index: first_dose,
                units: self.metadata.units.clone(),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labelled(columns: &[&str], labels: &[&str], assignment: &[usize]) -> StratumMap {
        StratumMap::new(
            columns.iter().map(|c| c.to_string()).collect(),
            labels
                .iter()
                .map(|l| columns.iter().map(|_| Some(l.to_string())).collect())
                .collect(),
            labels.iter().map(|l| l.to_string()).collect(),
            assignment.to_vec(),
        )
        .unwrap()
    }

    #[test]
    fn pooled_is_one_stratum_over_every_profile() {
        let m = StratumMap::pooled(4);
        assert!(m.is_pooled());
        assert_eq!(m.n_strata(), 1);
        assert_eq!(m.members(0), vec![0, 1, 2, 3]);
        assert_eq!(m.sizes(), vec![4]);
        assert_eq!(m.labels, vec![POOLED_LABEL.to_string()]);
    }

    #[test]
    fn members_and_sizes_follow_the_assignment() {
        let m = labelled(&["DOSE"], &["10", "20"], &[0, 1, 0, 1, 1]);
        assert!(!m.is_pooled());
        assert_eq!(m.members(0), vec![0, 2]);
        assert_eq!(m.members(1), vec![1, 3, 4]);
        assert_eq!(m.sizes(), vec![2, 3]);
        assert!(m.check_batch(5).is_ok());
        assert!(m.check_batch(4).is_err());
    }

    #[test]
    fn new_rejects_inconsistent_parts() {
        let col = vec!["DOSE".to_string()];
        let key = vec![vec![Some("10".to_string())]];
        // Out-of-range stratum index.
        assert!(StratumMap::new(col.clone(), key.clone(), vec!["10".into()], vec![0, 1]).is_err());
        // Empty stratum.
        assert!(StratumMap::new(
            col.clone(),
            vec![vec![Some("10".into())], vec![Some("20".into())]],
            vec!["10".into(), "20".into()],
            vec![0, 0]
        )
        .is_err());
        // Key arity does not match the columns.
        assert!(StratumMap::new(col, vec![vec![]], vec!["10".into()], vec![0]).is_err());
        // No strata at all.
        assert!(StratumMap::new(vec![], vec![], vec![], vec![]).is_err());
    }

    #[test]
    fn status_names_and_descriptions() {
        assert!(StratumStatus::Computed.is_computed());
        let s = StratumStatus::InsufficientProfiles {
            n_profiles: 2,
            min_profiles: 3,
        };
        assert!(!s.is_computed());
        assert_eq!(s.name(), "insufficient_profiles");
        assert!(s.describe().contains("2 profile(s), needs at least 3"));
        assert_eq!(
            serde_json::to_value(&s).unwrap(),
            serde_json::json!({"kind":"insufficient_profiles","n_profiles":2,"min_profiles":3})
        );
    }
}
