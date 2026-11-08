//! Output layer for group-aware outlier screening (issue #72).
//!
//! Only used when comparison strata are selected; the pooled formatters in
//! [`crate::outliers`] are untouched, so ungrouped output stays byte-identical.
//!
//! Every flag row carries its comparison stratum (`stratum`, the label such as `DOSE=10`) and
//! the stratum's profile count (`stratum_n_profiles`). Strata a tier could not fit are listed
//! with their status in the per-stratum summary. Profile identity in every row is the
//! global `profile_id`/`profile_index`, so an exclusion action keys to the same profile it
//! would in a pooled run.
//!
//! Counting convention, stated in the table header: a *flagged point* is one distinct
//! (profile, sampling occasion) cell; a *rule trigger* is one rule firing on a cell, so a
//! cell flagged by three rules is one flagged point and three rule triggers.

use opnca_types::{
    BatchInput, MetricSensitivityReport, OutlierScale, PointRuleTrigger,
    StratifiedCohortMeanReport, StratifiedMetricOutlierReport, StratifiedObservationReport,
    StratifiedTrajectoryReport, StratumMap, StratumStatus,
};
use serde::ser::{SerializeMap, Serializer};
use serde::Serialize;

use crate::metric_id;
use crate::outliers::metric_sensitivity_to_csv;

/// The results of a stratified screen, borrowed for formatting.
///
/// `sensitivity` is Tier 4 (leave-one-timepoint-out), which is per profile and identical to
/// the pooled run; it is reported unchanged.
pub struct StratifiedScreen<'a> {
    pub strata: &'a StratumMap,
    pub observation: &'a StratifiedObservationReport,
    pub trajectory: &'a StratifiedTrajectoryReport,
    pub metrics: &'a [StratifiedMetricOutlierReport],
    pub sensitivity: &'a [MetricSensitivityReport],
    pub bias: &'a [StratifiedCohortMeanReport],
}

/// Quotes a CSV field when it holds a comma, quote or line break (stratum labels such as
/// `COHORT=1, ARM=A` do).
fn csv_field(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn opt(v: Option<f64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

fn finite_or_empty(v: f64) -> String {
    if v.is_finite() {
        v.to_string()
    } else {
        String::new()
    }
}

impl StratifiedScreen<'_> {
    fn label_of(&self, profile_index: usize) -> &str {
        &self.strata.labels[self.strata.profile_stratum[profile_index]]
    }

    /// One row per rule trigger, with the stratum columns appended.
    pub fn observation_triggers_csv(&self) -> String {
        let sizes = self.strata.sizes();
        let mut out = String::from(
            "profile_id,profile_index,time_index,actual_time,concentration,rule,test_statistic,threshold,stratum,stratum_n_profiles\n",
        );
        for t in &self.observation.report.triggers {
            let s = self.strata.profile_stratum[t.profile_index];
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{}\n",
                t.profile_id.0,
                t.profile_index,
                t.time_index,
                t.actual_time,
                t.concentration,
                t.rule,
                t.test_statistic,
                t.threshold,
                csv_field(&self.strata.labels[s]),
                sizes[s]
            ));
        }
        out
    }

    /// One row per profile. A profile of a stratum that was skipped has an empty distance and
    /// is not flagged; `stratum_status` says why.
    pub fn trajectory_csv(&self, batch: &BatchInput) -> String {
        let sizes = self.strata.sizes();
        let mut out = String::from(
            "profile_id,profile_index,mahalanobis_distance,flagged_trajectory,max_loto_auc_swing,stratum,stratum_n_profiles,stratum_status\n",
        );
        let rep = &self.trajectory.report;
        for (i, pid) in batch.metadata.profile_ids.iter().enumerate() {
            let s = self.strata.profile_stratum[i];
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{}\n",
                pid.0,
                i,
                finite_or_empty(rep.mahalanobis_distance[i]),
                rep.flagged_profiles[i],
                rep.max_loto_auc_swing[i],
                csv_field(&self.strata.labels[s]),
                sizes[s],
                self.trajectory.strata[s].status.name()
            ));
        }
        out
    }

    /// One row per rule trigger; `clean_mean`/`clean_sd` are those of the trigger's stratum.
    pub fn metric_csv(&self, report: &StratifiedMetricOutlierReport) -> String {
        let sizes = self.strata.sizes();
        let mut out = String::from(
            "metric,profile_id,profile_index,value,rule,test_statistic,threshold,clean_mean,clean_sd,stratum,stratum_n_profiles\n",
        );
        let m = metric_id::token(report.metric);
        for t in &report.triggers {
            let s = self.strata.profile_stratum[t.profile_index];
            let st = &report.strata[s];
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{}\n",
                m,
                t.profile_id.0,
                t.profile_index,
                t.value,
                t.rule,
                t.test_statistic,
                t.threshold,
                st.clean_mean,
                st.clean_sd,
                csv_field(&self.strata.labels[s]),
                sizes[s]
            ));
        }
        out
    }

    /// Tier 5 rows. Every stratum emits at least one row: its influential samples, or (as in
    /// the pooled report for Tmax) a bare cohort-mean row, or a status-only row when skipped.
    pub fn cohort_mean_csv(&self, report: &StratifiedCohortMeanReport) -> String {
        let mut out = String::from(
            "metric,mean_kind,cohort_mean,profile_id,profile_index,time_index,actual_time,concentration,d_mean_d_conc,leverage_score,stratum,stratum_n_profiles,stratum_status\n",
        );
        let m = metric_id::token(report.metric);
        for (s, summary) in report.strata.iter().enumerate() {
            let label = csv_field(&self.strata.labels[s]);
            let tail = format!("{label},{},{}", summary.n_profiles, summary.status.name());
            let samples: Vec<_> = report
                .top_influential_samples
                .iter()
                .filter(|e| self.strata.profile_stratum[e.profile_index] == s)
                .collect();
            if samples.is_empty() {
                out.push_str(&format!(
                    "{},{:?},{},,,,,,,,{}\n",
                    m,
                    report.mean_kind,
                    opt(summary.cohort_mean),
                    tail
                ));
                continue;
            }
            for e in samples {
                out.push_str(&format!(
                    "{},{:?},{},{},{},{},{},{},{},{},{}\n",
                    m,
                    report.mean_kind,
                    opt(summary.cohort_mean),
                    e.profile_id.0,
                    e.profile_index,
                    e.time_index,
                    e.actual_time,
                    e.concentration,
                    e.d_gmr_d_conc,
                    e.leverage_score,
                    tail
                ));
            }
        }
        out
    }

    /// One row per stratum per tier: the effective profile count, whether the tier was fitted,
    /// and the stratum's own fit statistics.
    pub fn strata_summary_csv(&self) -> String {
        let mut out = String::from(
            "tier,metric,stratum,n_profiles,status,max_occasion_cohort,cutoff,clean_mean,clean_sd,cohort_mean\n",
        );
        let computed = StratumStatus::Computed.name();
        for s in &self.observation.strata {
            out.push_str(&format!(
                "observation,,{},{},{},{},,,,\n",
                csv_field(&self.strata.labels[s.stratum]),
                s.n_profiles,
                computed,
                s.max_occasion_cohort
            ));
        }
        for s in &self.trajectory.strata {
            out.push_str(&format!(
                "trajectory,,{},{},{},,{},,,\n",
                csv_field(&self.strata.labels[s.stratum]),
                s.n_profiles,
                s.status.name(),
                opt(s.cutoff)
            ));
        }
        for rep in self.metrics {
            for s in &rep.strata {
                out.push_str(&format!(
                    "metric,{},{},{},{},,,{},{},\n",
                    metric_id::token(rep.metric),
                    csv_field(&self.strata.labels[s.stratum]),
                    s.n_profiles,
                    computed,
                    finite_or_empty(s.clean_mean),
                    finite_or_empty(s.clean_sd)
                ));
            }
        }
        for rep in self.bias {
            for s in &rep.strata {
                out.push_str(&format!(
                    "bias_sensitivity,{},{},{},{},,,,,{}\n",
                    metric_id::token(rep.metric),
                    csv_field(&self.strata.labels[s.stratum]),
                    s.n_profiles,
                    s.status.name(),
                    opt(s.cohort_mean)
                ));
            }
        }
        out
    }

    /// Every section as CSV, in the order of the pooled output, blank-line separated, with the
    /// per-stratum summary last. Tier 4 (per profile, unchanged by strata) is the pooled
    /// section as is.
    pub fn to_csv(&self, batch: &BatchInput) -> String {
        let mut out = self.observation_triggers_csv();
        out.push('\n');
        out.push_str(&self.trajectory_csv(batch));
        for rep in self.metrics {
            out.push('\n');
            out.push_str(&self.metric_csv(rep));
        }
        for rep in self.sensitivity {
            out.push('\n');
            out.push_str(&metric_sensitivity_to_csv(batch, rep));
        }
        for rep in self.bias {
            out.push('\n');
            out.push_str(&self.cohort_mean_csv(rep));
        }
        out.push('\n');
        out.push_str(&self.strata_summary_csv());
        out
    }

    /// Terminal text.
    pub fn to_table(
        &self,
        batch: &BatchInput,
        trajectory_quantile: f64,
        scale: OutlierScale,
    ) -> String {
        const RULE: &str =
            "================================================================================\n";
        let rep = &self.observation.report;
        let n_profiles = batch.metadata.profile_ids.len();
        let flagged_points: usize = rep.flags_per_profile.iter().sum();
        let sizes = self.strata.sizes();

        let mut out = format!(
            "{RULE}COMPARISON STRATA: {} ({} stratum/strata)\n{RULE}",
            self.strata.columns.join(", "),
            self.strata.n_strata()
        );
        for (s, label) in self.strata.labels.iter().enumerate() {
            out.push_str(&format!("  {label:<32} {:>4} profile(s)\n", sizes[s]));
        }
        out.push_str(
            "Cohort-relative checks (point fences, trajectory shape, parameter fences, cohort bias)\n\
             are fitted within each stratum. Kinetic curvature and leave-one-timepoint-out\n\
             sensitivity are within-profile and unaffected by strata.\n",
        );

        out.push_str(&format!(
            "\n{RULE}OBSERVATION OUTLIER SCREENING: {flagged_points} flagged point(s) from {} rule \
             trigger(s) across {n_profiles} profile(s)\n{RULE}",
            rep.triggers.len()
        ));
        if rep.triggers.is_empty() {
            out.push_str("No observation outliers detected under active statistical rules.\n");
        } else {
            out.push_str(&format!(
                "{:<12} {:<22} {:>8} {:>10} {:<18} {:>12} {:>12}\n",
                "profile_id", "stratum", "time", "conc", "rule", "statistic", "threshold"
            ));
            out.push_str(&format!("{:-<100}\n", ""));
            for t in &rep.triggers {
                out.push_str(&self.trigger_row(t));
            }
        }
        out.push_str(RULE);

        out.push_str(&format!(
            "\n{RULE}TRAJECTORY OUTLIER DETECTION (Mahalanobis Distance > {trajectory_quantile:.2} quantile within each stratum, scale={scale:?})\n{RULE}"
        ));
        for s in &self.trajectory.strata {
            let label = &self.strata.labels[s.stratum];
            match &s.status {
                StratumStatus::Computed => {
                    let flagged: Vec<&str> = self
                        .strata
                        .members(s.stratum)
                        .into_iter()
                        .filter(|&p| self.trajectory.report.flagged_profiles[p])
                        .map(|p| batch.metadata.profile_ids[p].0.as_str())
                        .collect();
                    out.push_str(&format!(
                        "{label} (n = {}): cutoff {:.4}; flagged (N = {}): {:?}\n",
                        s.n_profiles,
                        s.cutoff.unwrap_or(f64::NAN),
                        flagged.len(),
                        flagged
                    ));
                }
                other => out.push_str(&format!(
                    "{label} (n = {}): not screened ({}); this does not mean the stratum is clean\n",
                    s.n_profiles,
                    other.describe()
                )),
            }
        }
        out.push_str(RULE);

        for rep in self.metrics {
            out.push_str(&format!(
                "\nMETRIC OUTLIERS ({}): {} profile(s) flagged\n",
                metric_id::token(rep.metric),
                rep.outlier_indices.len()
            ));
            for s in &rep.strata {
                out.push_str(&format!(
                    "  {} (n = {}): Clean Mean = {:.4}, SD = {:.4}\n",
                    self.strata.labels[s.stratum], s.n_profiles, s.clean_mean, s.clean_sd
                ));
            }
            for t in &rep.triggers {
                out.push_str(&format!(
                    "  - Profile: {:<12} | Stratum: {:<18} | Value: {:.4} | Rule: {:<18} | Stat: {:.4} (Thresh: {:.4})\n",
                    t.profile_id.0,
                    self.label_of(t.profile_index),
                    t.value,
                    t.rule,
                    t.test_statistic,
                    t.threshold
                ));
            }
        }

        if !self.bias.is_empty() {
            out.push_str(&format!(
                "\n{RULE}COHORT BIAS SENSITIVITY (within each stratum; no crossover contrast required)\n{RULE}"
            ));
            for rep in self.bias {
                out.push_str(&format!(
                    "Metric: {:<10} | Mean Kind: {:?}\n",
                    metric_id::token(rep.metric),
                    rep.mean_kind
                ));
                for s in &rep.strata {
                    let label = &self.strata.labels[s.stratum];
                    match s.cohort_mean {
                        Some(mean) => out.push_str(&format!(
                            "  {label} (n = {}): Cohort Mean = {mean:.4}\n",
                            s.n_profiles
                        )),
                        None => out.push_str(&format!(
                            "  {label} (n = {}): not computed ({})\n",
                            s.n_profiles,
                            s.status.describe()
                        )),
                    }
                    for e in rep
                        .top_influential_samples
                        .iter()
                        .filter(|e| self.strata.profile_stratum[e.profile_index] == s.stratum)
                        .take(3)
                    {
                        out.push_str(&format!(
                            "    - Profile: {:<12} | t = {:.3} | C = {:.4} | d(mean)/d(C) = {:.6}\n",
                            e.profile_id.0, e.actual_time, e.concentration, e.d_gmr_d_conc
                        ));
                    }
                }
            }
            out.push_str(RULE);
        }
        out
    }

    fn trigger_row(&self, t: &PointRuleTrigger) -> String {
        format!(
            "{:<12} {:<22} {:>8.3} {:>10.4} {:<18} {:>12.4} {:>12.4}\n",
            t.profile_id.0,
            self.label_of(t.profile_index),
            t.actual_time,
            t.concentration,
            t.rule,
            t.test_statistic,
            t.threshold
        )
    }

    /// Pretty-printed JSON. Each trigger and influential sample carries its stratum label and
    /// size; `comparison_strata.profile_stratum` maps every profile index to its stratum.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&JsonView(self))
    }

    fn strata_json(&self) -> serde_json::Value {
        let sizes = self.strata.sizes();
        serde_json::json!({
            "columns": self.strata.columns,
            "strata": self.strata.labels.iter().enumerate().map(|(s, label)| {
                let key: serde_json::Map<String, serde_json::Value> = self
                    .strata
                    .columns
                    .iter()
                    .zip(&self.strata.keys[s])
                    .map(|(c, v)| (c.clone(), serde_json::json!(v)))
                    .collect();
                serde_json::json!({
                    "index": s,
                    "label": label,
                    "key": key,
                    "n_profiles": sizes[s],
                })
            }).collect::<Vec<_>>(),
            "profile_stratum": self.strata.profile_stratum,
        })
    }
}

/// A trigger with its stratum, flattened into the trigger's own fields.
#[derive(Serialize)]
struct Tagged<'a, T: Serialize> {
    #[serde(flatten)]
    item: &'a T,
    stratum: &'a str,
    stratum_n_profiles: usize,
}

struct JsonView<'a, 'b>(&'b StratifiedScreen<'a>);

impl Serialize for JsonView<'_, '_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let sc = self.0;
        let sizes = sc.strata.sizes();
        let tag = |profile_index: usize| {
            let s = sc.strata.profile_stratum[profile_index];
            (sc.strata.labels[s].as_str(), sizes[s])
        };

        let obs = &sc.observation.report;
        let observation = serde_json::json!({
            "flagged_mask": obs.flagged_mask,
            "test_statistics": obs.test_statistics,
            "flags_per_profile": obs.flags_per_profile,
            "triggers": obs.triggers.iter().map(|t| {
                let (stratum, n) = tag(t.profile_index);
                Tagged { item: t, stratum, stratum_n_profiles: n }
            }).collect::<Vec<_>>(),
            "strata": sc.observation.strata,
        });
        let traj = &sc.trajectory.report;
        let trajectory = serde_json::json!({
            "mahalanobis_distance": traj.mahalanobis_distance,
            "flagged_profiles": traj.flagged_profiles,
            "max_loto_auc_swing": traj.max_loto_auc_swing,
            "strata": sc.trajectory.strata,
        });
        let metrics: Vec<_> = sc
            .metrics
            .iter()
            .map(|m| {
                serde_json::json!({
                    "metric": m.metric,
                    "outlier_indices": m.outlier_indices,
                    "triggers": m.triggers.iter().map(|t| {
                        let (stratum, n) = tag(t.profile_index);
                        Tagged { item: t, stratum, stratum_n_profiles: n }
                    }).collect::<Vec<_>>(),
                    "strata": m.strata,
                })
            })
            .collect();
        let bias: Vec<_> = sc
            .bias
            .iter()
            .map(|b| {
                serde_json::json!({
                    "metric": b.metric,
                    "mean_kind": b.mean_kind,
                    "d_mean_d_conc": b.d_mean_d_conc,
                    "top_influential_samples": b.top_influential_samples.iter().map(|e| {
                        let (stratum, n) = tag(e.profile_index);
                        Tagged { item: e, stratum, stratum_n_profiles: n }
                    }).collect::<Vec<_>>(),
                    "strata": b.strata,
                })
            })
            .collect();

        let mut map = serializer.serialize_map(Some(6))?;
        map.serialize_entry("comparison_strata", &sc.strata_json())?;
        map.serialize_entry("observation_screening", &observation)?;
        map.serialize_entry("trajectory_detection", &trajectory)?;
        map.serialize_entry("metric_screening", &metrics)?;
        map.serialize_entry("sensitivity_leverage", sc.sensitivity)?;
        map.serialize_entry("bias_sensitivity", &bias)?;
        map.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_fields_with_commas_or_quotes_are_quoted() {
        assert_eq!(csv_field("DOSE=10"), "DOSE=10");
        assert_eq!(csv_field("COHORT=1, ARM=A"), "\"COHORT=1, ARM=A\"");
        assert_eq!(csv_field("a\"b"), "\"a\"\"b\"");
    }

    #[test]
    fn nan_distance_is_an_empty_cell() {
        assert_eq!(finite_or_empty(f64::NAN), "");
        assert_eq!(finite_or_empty(1.5), "1.5");
        assert_eq!(opt(None), "");
        assert_eq!(opt(Some(2.0)), "2");
    }
}
