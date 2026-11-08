//! Profile grouping metadata and grouped descriptive summaries (issue #68).
//!
//! Grouping columns (cohort, arm, dose, ...) are *profile metadata*: they label a
//! concentration-time profile but do not identify it and never enter the batch the
//! engines see. Nothing here touches `RawColumns`, `BatchMetadata`, `input_hash` or
//! `plan_hash`, so selecting grouping columns cannot change an estimate.
//!
//! The summaries are plain descriptive statistics over the per-profile estimates the
//! engines already returned. They are keyed by the full group tuple, metric, estimand,
//! unit and imputation sensitivity variant, so distinct estimands are never pooled;
//! only `ok` results with a finite value contribute, and every other status is counted
//! in its own column rather than dropped silently.
//!
//! The CLI, the application/MCP layer and the R package all use this module, so their
//! group labels, counts and statistics agree by construction.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use opnca_types::{MetricResult, QualityFlag, ResultStatus, StratumMap};
use serde::ser::{SerializeMap, Serializer};
use serde::Serialize;
use thiserror::Error;

use crate::error::IoError;
use crate::metric_id;
use crate::output::{estimand_str, flag_str, status_str, RESULT_CSV_COLUMNS};

pub const GROUP_SUMMARY_SCHEMA_VERSION: &str = "opnca-group-summary/v1";

/// Columns of the grouped-summary CSV after the group columns.
pub const GROUP_SUMMARY_CSV_COLUMNS: &[&str] = &[
    "metric",
    "estimand",
    "sensitivity_index",
    "sensitivity_shift_log",
    "unit",
    "n_profiles",
    "n_contributing",
    "n_not_identifiable",
    "n_insufficient_data",
    "n_failed",
    "n_flagged",
    "n_positive",
    "mean",
    "sd",
    "cv_pct",
    "geomean",
    "geocv_pct",
    "median",
    "min",
    "max",
];

#[derive(Debug, Clone, PartialEq, Error)]
pub enum GroupingError {
    #[error("grouping column {0:?} is listed more than once")]
    DuplicateColumn(String),
    #[error("grouping column {0:?} is not a column of the input")]
    UnknownColumn(String),
    #[error("grouping column name {0:?} is reserved for an output column; rename it in the input")]
    ReservedColumn(String),
    #[error("grouping column name must not be empty")]
    EmptyColumnName,
    #[error(
        "grouping column {column:?} is not constant within profile {profile:?} (values: {values}); \
         a grouping value must be constant within a profile: add identity columns that \
         separate the profiles or correct the source data{more}"
    )]
    Inconsistent {
        column: String,
        profile: String,
        values: String,
        more: String,
    },
    #[error("{column:?} is not a declared grouping column (declared: {declared})")]
    UndeclaredColumn { column: String, declared: String },
    #[error("profile {0:?} has results but no grouping record")]
    UnknownProfile(String),
    #[error("grouping input is malformed: {0}")]
    Malformed(String),
}

/// Normalise one raw grouping cell. Values are trimmed. A blank cell or the exact
/// token `NA` is missing (`None`), matching R's `read.csv` default. A finite number is
/// written in its shortest round-trip form, so `10`, `10.0` and `1e1` are one group
/// whether the column arrived as CSV text or as an R numeric vector.
pub fn normalize_group_value(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.is_empty() || t == "NA" {
        return None;
    }
    match t.parse::<f64>() {
        Ok(x) if x.is_finite() => Some(format!("{x}")),
        _ => Some(t.to_string()),
    }
}

/// The composite profile key used by prepared datasets (`PROFILE_KEY`) and the R
/// interface's multi-column `id`: the parts joined with `|`, with `\` and `|` escaped.
pub fn composite_profile_key<S: AsRef<str>>(parts: &[S]) -> String {
    parts
        .iter()
        .map(|v| v.as_ref().replace('\\', "\\\\").replace('|', "\\|"))
        .collect::<Vec<_>>()
        .join("|")
}

/// Reject empty, duplicated or reserved grouping column names.
pub fn check_group_column_names<S: AsRef<str>>(columns: &[S]) -> Result<(), GroupingError> {
    let mut seen = BTreeSet::new();
    for c in columns {
        let c = c.as_ref();
        if c.trim().is_empty() {
            return Err(GroupingError::EmptyColumnName);
        }
        if !seen.insert(c) {
            return Err(GroupingError::DuplicateColumn(c.to_string()));
        }
        if c == "profile_id"
            || RESULT_CSV_COLUMNS.contains(&c)
            || GROUP_SUMMARY_CSV_COLUMNS.contains(&c)
        {
            return Err(GroupingError::ReservedColumn(c.to_string()));
        }
    }
    Ok(())
}

/// An ordered list of `(column, value)` pairs, serialised as a JSON object in column
/// order with `null` for a missing value.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GroupValues(pub Vec<(String, Option<String>)>);

impl GroupValues {
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl Serialize for GroupValues {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (k, v) in &self.0 {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Per-profile grouping values, validated constant within each profile.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ProfileGroups {
    columns: Vec<String>,
    profiles: Vec<String>,
    values: Vec<Vec<Option<String>>>,
    index: HashMap<String, usize>,
}

impl ProfileGroups {
    /// Build from row-level data. `ids[i]` is the profile of row `i`;
    /// `values[c][i]` is the raw value of grouping column `c` on row `i` (`None` for
    /// an R `NA`). Profiles keep first-seen order.
    pub fn from_rows<S: AsRef<str>>(
        ids: &[S],
        columns: &[String],
        values: &[Vec<Option<String>>],
    ) -> Result<Self, GroupingError> {
        check_group_column_names(columns)?;
        if values.len() != columns.len() {
            return Err(GroupingError::Malformed(format!(
                "{} grouping columns but {} value vectors",
                columns.len(),
                values.len()
            )));
        }
        for (c, v) in columns.iter().zip(values) {
            if v.len() != ids.len() {
                return Err(GroupingError::Malformed(format!(
                    "grouping column {c:?} has {} values for {} rows",
                    v.len(),
                    ids.len()
                )));
            }
        }
        let mut out = ProfileGroups {
            columns: columns.to_vec(),
            ..Default::default()
        };
        // distinct[p][c] = distinct normalised values of column c within profile p.
        let mut distinct: Vec<Vec<BTreeSet<Option<String>>>> = Vec::new();
        for (row, id) in ids.iter().enumerate() {
            let id = id.as_ref();
            let p = match out.index.get(id) {
                Some(&p) => p,
                None => {
                    let p = out.profiles.len();
                    out.index.insert(id.to_string(), p);
                    out.profiles.push(id.to_string());
                    out.values.push(
                        values
                            .iter()
                            .map(|v| v[row].as_deref().and_then(normalize_group_value))
                            .collect(),
                    );
                    distinct.push(vec![BTreeSet::new(); columns.len()]);
                    p
                }
            };
            for (set, v) in distinct[p].iter_mut().zip(values) {
                set.insert(v[row].as_deref().and_then(normalize_group_value));
            }
        }
        let mut bad: Vec<(usize, usize)> = Vec::new();
        for (p, cols) in distinct.iter().enumerate() {
            for (c, set) in cols.iter().enumerate() {
                if set.len() > 1 {
                    bad.push((p, c));
                }
            }
        }
        if let Some(&(p, c)) = bad.first() {
            let values = distinct[p][c]
                .iter()
                .map(|v| match v {
                    Some(s) => format!("{s:?}"),
                    None => "<missing>".to_string(),
                })
                .collect::<Vec<_>>()
                .join(", ");
            let more = if bad.len() > 1 {
                format!(" ({} more profile/column pairs differ)", bad.len() - 1)
            } else {
                String::new()
            };
            return Err(GroupingError::Inconsistent {
                column: columns[c].clone(),
                profile: out.profiles[p].clone(),
                values,
                more,
            });
        }
        Ok(out)
    }

    /// No grouping columns: every profile belongs to one overall group.
    pub fn none() -> Self {
        Self::default()
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn is_empty(&self) -> bool {
        self.columns.is_empty()
    }

    pub fn profiles(&self) -> &[String] {
        &self.profiles
    }

    /// The values of `profile` in column order; `None` if the profile is unknown.
    pub fn values_of(&self, profile: &str) -> Option<&[Option<String>]> {
        self.index.get(profile).map(|&p| self.values[p].as_slice())
    }

    /// The labelled values of `profile`; empty when there are no grouping columns.
    pub fn group_values(&self, profile: &str) -> GroupValues {
        match self.values_of(profile) {
            Some(v) => GroupValues(
                self.columns
                    .iter()
                    .cloned()
                    .zip(v.iter().cloned())
                    .collect(),
            ),
            None => GroupValues(self.columns.iter().map(|c| (c.clone(), None)).collect()),
        }
    }

    /// The values of `profile` in the columns `cols` (indices into the declared columns).
    /// Empty when there are no grouping columns. A missing value is its own tuple level.
    fn tuple_of(
        &self,
        profile: &str,
        cols: &[usize],
    ) -> Result<Vec<Option<String>>, GroupingError> {
        if self.is_empty() {
            return Ok(Vec::new());
        }
        let v = self
            .values_of(profile)
            .ok_or_else(|| GroupingError::UnknownProfile(profile.to_string()))?;
        Ok(cols.iter().map(|&c| v[c].clone()).collect())
    }

    /// The comparison strata of a batch for group-aware outlier screening (issue #72).
    ///
    /// `profile_ids` are the batch's profile ids in batch order. `by` selects a subset of
    /// the declared grouping columns, in the requested order (`None`: every declared column;
    /// an undeclared or repeated column is an error). Two profiles share a stratum exactly
    /// when their value tuples are equal; a missing value is its own level, as in
    /// [`summarize`], so a profile is never dropped and never silently pooled into another
    /// group. Strata are numbered by first appearance in batch order. With no columns
    /// selected the map is the pooled one-stratum map.
    ///
    /// Membership is validated once per profile: [`ProfileGroups::from_rows`] has already
    /// required every value to be constant within its profile, and a batch profile with no
    /// grouping record is an error.
    pub fn stratum_map<S: AsRef<str>>(
        &self,
        profile_ids: &[S],
        by: Option<&[String]>,
    ) -> Result<StratumMap, GroupingError> {
        let cols = resolve_by(self, by)?;
        if cols.is_empty() {
            return Ok(StratumMap::pooled(profile_ids.len()));
        }
        let columns: Vec<String> = cols.iter().map(|&c| self.columns[c].clone()).collect();

        let mut rank: HashMap<Vec<Option<String>>, usize> = HashMap::new();
        let mut keys: Vec<Vec<Option<String>>> = Vec::new();
        let mut profile_stratum = Vec::with_capacity(profile_ids.len());
        for id in profile_ids {
            let tuple = self.tuple_of(id.as_ref(), &cols)?;
            let s = *rank.entry(tuple.clone()).or_insert_with(|| {
                keys.push(tuple);
                keys.len() - 1
            });
            profile_stratum.push(s);
        }
        let labels = keys
            .iter()
            .map(|key| {
                columns
                    .iter()
                    .zip(key)
                    .map(|(c, v)| format!("{c}={}", v.as_deref().unwrap_or("(missing)")))
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .collect();
        StratumMap::new(columns, keys, labels, profile_stratum).map_err(GroupingError::Malformed)
    }

    /// For each grouping column, the number of profiles whose value is missing.
    pub fn missing_counts(&self) -> Vec<(String, usize)> {
        self.columns
            .iter()
            .enumerate()
            .map(|(c, name)| {
                (
                    name.clone(),
                    self.values.iter().filter(|v| v[c].is_none()).count(),
                )
            })
            .filter(|(_, n)| *n > 0)
            .collect()
    }

    /// One `note:` line per column with missing values, or none.
    pub fn missing_notes(&self) -> Vec<String> {
        self.missing_counts()
            .into_iter()
            .map(|(c, n)| {
                format!(
                    "note: grouping column {c:?} is missing for {n} profile(s); they form their own (missing) group"
                )
            })
            .collect()
    }
}

/// Read the grouping columns of a CSV alongside its profile id column. Header names
/// match exactly, as in [`crate::input::read_csv`].
pub fn read_profile_groups(
    path: &Path,
    id_column: &str,
    columns: &[String],
) -> Result<ProfileGroups, IoError> {
    check_group_column_names(columns)?;
    if columns.is_empty() {
        return Ok(ProfileGroups::none());
    }
    let mut reader = csv::Reader::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })?;
    let headers = reader
        .headers()
        .map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?
        .clone();
    let index_of = |name: &str| -> Result<usize, IoError> {
        headers
            .iter()
            .position(|h| h == name)
            .ok_or_else(|| IoError::MissingColumn {
                path: path.display().to_string(),
                column: name.to_string(),
            })
    };
    let id_idx = index_of(id_column)?;
    let idx = columns
        .iter()
        .map(|c| index_of(c))
        .collect::<Result<Vec<_>, _>>()?;
    let mut ids = Vec::new();
    let mut values: Vec<Vec<Option<String>>> = vec![Vec::new(); columns.len()];
    for record in reader.records() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        ids.push(record.get(id_idx).unwrap_or_default().to_string());
        for (c, &i) in idx.iter().enumerate() {
            values[c].push(record.get(i).map(str::to_string));
        }
    }
    Ok(ProfileGroups::from_rows(&ids, columns, &values)?)
}

/// One per-profile result as the summary sees it: tokens, not engine types, so the
/// CLI (`MetricResult`) and the application (`ResultRow`) feed the same code.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryInput {
    pub profile_id: String,
    pub metric: String,
    pub estimand: String,
    pub unit: String,
    pub status: String,
    pub value: Option<f64>,
    /// Any quality flag other than the estimand markers (`is_quality_flagged`).
    pub flagged: bool,
    pub sensitivity_index: Option<usize>,
    pub sensitivity_shift_log: Option<f64>,
}

/// Whether a set of flag tokens contains a flag other than the two that only mark the
/// estimand (`model_assisted_estimate`, `multiple_imputation_estimate`); those are
/// already part of the summary key and would otherwise flag every such row.
pub fn is_quality_flagged<S: AsRef<str>>(flags: &[S]) -> bool {
    flags.iter().any(|f| {
        let f = f.as_ref();
        f != flag_str(QualityFlag::ModelAssistedEstimate)
            && f != flag_str(QualityFlag::MultipleImputationEstimate)
    })
}

/// Summary inputs from engine results aligned with `profile_ids`.
pub fn summary_inputs(profile_ids: &[String], results: &[Vec<MetricResult>]) -> Vec<SummaryInput> {
    let mut out = Vec::new();
    for (id, rows) in profile_ids.iter().zip(results) {
        for r in rows {
            let flags: Vec<&str> = r.flags.iter().map(|f| flag_str(*f)).collect();
            let imputation = r.provenance.imputation.as_ref();
            out.push(SummaryInput {
                profile_id: id.clone(),
                metric: metric_id::token(r.metric).to_string(),
                estimand: estimand_str(r.estimand).to_string(),
                unit: r.unit.clone(),
                status: status_str(r.status).to_string(),
                value: r.value,
                flagged: is_quality_flagged(&flags),
                sensitivity_index: imputation.map(|x| x.sensitivity_index),
                sensitivity_shift_log: imputation.map(|x| x.sensitivity_shift_log),
            });
        }
    }
    out
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupSummaryRow {
    pub group: GroupValues,
    pub metric: String,
    pub estimand: String,
    pub sensitivity_index: Option<usize>,
    pub sensitivity_shift_log: Option<f64>,
    pub unit: String,
    /// Profiles in the group with a result for this metric/estimand.
    pub n_profiles: usize,
    /// Profiles with status `ok` and a finite value: the only ones in the statistics.
    pub n_contributing: usize,
    pub n_not_identifiable: usize,
    pub n_insufficient_data: usize,
    pub n_failed: usize,
    /// Contributing or not, profiles whose result carries a quality flag.
    pub n_flagged: usize,
    /// Contributing profiles with a strictly positive value (the geometric statistics).
    pub n_positive: usize,
    pub mean: Option<f64>,
    pub sd: Option<f64>,
    pub cv_pct: Option<f64>,
    pub geomean: Option<f64>,
    pub geocv_pct: Option<f64>,
    pub median: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GroupSummary {
    pub schema_version: String,
    pub group_columns: Vec<String>,
    pub rows: Vec<GroupSummaryRow>,
}

/// Resolve `by` (a subset of the declared columns, in the requested order) to column
/// indices. `None` means every declared column.
pub fn resolve_by(
    groups: &ProfileGroups,
    by: Option<&[String]>,
) -> Result<Vec<usize>, GroupingError> {
    let Some(by) = by else {
        return Ok((0..groups.columns.len()).collect());
    };
    let mut seen = BTreeSet::new();
    by.iter()
        .map(|c| {
            if !seen.insert(c.as_str()) {
                return Err(GroupingError::DuplicateColumn(c.clone()));
            }
            groups.columns.iter().position(|d| d == c).ok_or_else(|| {
                GroupingError::UndeclaredColumn {
                    column: c.clone(),
                    declared: if groups.columns.is_empty() {
                        "none".to_string()
                    } else {
                        groups.columns.join(", ")
                    },
                }
            })
        })
        .collect()
}

fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

fn sample_sd(xs: &[f64]) -> Option<f64> {
    if xs.len() < 2 {
        return None;
    }
    let m = mean(xs);
    Some((xs.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (xs.len() - 1) as f64).sqrt())
}

fn median(xs: &[f64]) -> f64 {
    let mut s = xs.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let mid = s.len() / 2;
    if s.len() % 2 == 1 {
        s[mid]
    } else {
        (s[mid - 1] + s[mid]) / 2.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct MetricKey {
    metric: String,
    estimand: String,
    sensitivity_index: Option<usize>,
    sensitivity_shift_bits: Option<u64>,
    unit: String,
}

/// The status a summary counts: an `ok` result without a finite value is counted as
/// `failed`, as the application's result rows report it, so no row is left out of
/// every count.
fn effective_status(r: &SummaryInput) -> &str {
    let ok = status_str(ResultStatus::Ok);
    if r.status == ok && !r.value.is_some_and(f64::is_finite) {
        status_str(ResultStatus::Failed)
    } else {
        &r.status
    }
}

/// Grouped descriptive summary of per-profile results.
///
/// Rows are ordered by the first appearance of each group tuple (profile order), then
/// by the first appearance of each metric/estimand/variant/unit.
pub fn summarize(
    inputs: &[SummaryInput],
    groups: &ProfileGroups,
    by: Option<&[String]>,
) -> Result<GroupSummary, GroupingError> {
    let cols = resolve_by(groups, by)?;
    let group_columns: Vec<String> = cols.iter().map(|&c| groups.columns[c].clone()).collect();

    let mut tuple_rank: HashMap<Vec<Option<String>>, usize> = HashMap::new();
    let mut tuples: Vec<Vec<Option<String>>> = Vec::new();
    let mut metric_rank: HashMap<MetricKey, usize> = HashMap::new();
    let mut metric_keys: Vec<(MetricKey, Option<f64>)> = Vec::new();
    // (tuple, metric) -> member inputs
    let mut cells: HashMap<(usize, usize), Vec<&SummaryInput>> = HashMap::new();

    for input in inputs {
        let tuple = groups.tuple_of(&input.profile_id, &cols)?;
        let t = *tuple_rank.entry(tuple.clone()).or_insert_with(|| {
            tuples.push(tuple);
            tuples.len() - 1
        });
        let key = MetricKey {
            metric: input.metric.clone(),
            estimand: input.estimand.clone(),
            sensitivity_index: input.sensitivity_index,
            sensitivity_shift_bits: input.sensitivity_shift_log.map(f64::to_bits),
            unit: input.unit.clone(),
        };
        let m = match metric_rank.get(&key) {
            Some(&m) => m,
            None => {
                metric_rank.insert(key.clone(), metric_keys.len());
                metric_keys.push((key, input.sensitivity_shift_log));
                metric_keys.len() - 1
            }
        };
        cells.entry((t, m)).or_default().push(input);
    }

    let mut rows = Vec::new();
    for (t, tuple) in tuples.iter().enumerate() {
        for (m, (key, shift)) in metric_keys.iter().enumerate() {
            let Some(members) = cells.get(&(t, m)) else {
                continue;
            };
            let profiles: BTreeSet<&str> = members.iter().map(|r| r.profile_id.as_str()).collect();
            let count = |s: &str| members.iter().filter(|r| effective_status(r) == s).count();
            let xs: Vec<f64> = members
                .iter()
                .filter(|r| r.status == status_str(ResultStatus::Ok))
                .filter_map(|r| r.value.filter(|v| v.is_finite()))
                .collect();
            let logs: Vec<f64> = xs.iter().filter(|&&v| v > 0.0).map(|v| v.ln()).collect();
            let (m_, sd) = if xs.is_empty() {
                (None, None)
            } else {
                (Some(mean(&xs)), sample_sd(&xs))
            };
            let log_sd = sample_sd(&logs);
            rows.push(GroupSummaryRow {
                group: GroupValues(
                    group_columns
                        .iter()
                        .cloned()
                        .zip(tuple.iter().cloned())
                        .collect(),
                ),
                metric: key.metric.clone(),
                estimand: key.estimand.clone(),
                sensitivity_index: key.sensitivity_index,
                sensitivity_shift_log: *shift,
                unit: key.unit.clone(),
                n_profiles: profiles.len(),
                n_contributing: xs.len(),
                n_not_identifiable: count(status_str(ResultStatus::NotIdentifiable)),
                n_insufficient_data: count(status_str(ResultStatus::InsufficientData)),
                n_failed: count(status_str(ResultStatus::Failed)),
                n_flagged: members.iter().filter(|r| r.flagged).count(),
                n_positive: logs.len(),
                mean: m_,
                sd,
                cv_pct: match (sd, m_) {
                    (Some(s), Some(m)) if m != 0.0 => Some(s / m.abs() * 100.0),
                    _ => None,
                },
                geomean: if logs.is_empty() {
                    None
                } else {
                    Some(mean(&logs).exp())
                },
                geocv_pct: log_sd.map(|s| ((s * s).exp() - 1.0).sqrt() * 100.0),
                median: (!xs.is_empty()).then(|| median(&xs)),
                min: xs.iter().copied().reduce(f64::min),
                max: xs.iter().copied().reduce(f64::max),
            });
        }
    }
    Ok(GroupSummary {
        schema_version: GROUP_SUMMARY_SCHEMA_VERSION.to_string(),
        group_columns,
        rows,
    })
}

/// The CSV header of a grouped summary: the group columns, then
/// [`GROUP_SUMMARY_CSV_COLUMNS`].
pub fn group_summary_header(summary: &GroupSummary) -> Vec<String> {
    summary
        .group_columns
        .iter()
        .cloned()
        .chain(GROUP_SUMMARY_CSV_COLUMNS.iter().map(|s| s.to_string()))
        .collect()
}

/// One CSV record per summary row, aligned with [`group_summary_header`]. Missing
/// group values and statistics are empty cells.
pub fn group_summary_records(summary: &GroupSummary) -> Vec<Vec<String>> {
    let num = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
    summary
        .rows
        .iter()
        .map(|r| {
            let mut rec: Vec<String> = r
                .group
                .0
                .iter()
                .map(|(_, v)| v.clone().unwrap_or_default())
                .collect();
            rec.extend([
                r.metric.clone(),
                r.estimand.clone(),
                r.sensitivity_index
                    .map(|x| x.to_string())
                    .unwrap_or_default(),
                num(r.sensitivity_shift_log),
                r.unit.clone(),
                r.n_profiles.to_string(),
                r.n_contributing.to_string(),
                r.n_not_identifiable.to_string(),
                r.n_insufficient_data.to_string(),
                r.n_failed.to_string(),
                r.n_flagged.to_string(),
                r.n_positive.to_string(),
                num(r.mean),
                num(r.sd),
                num(r.cv_pct),
                num(r.geomean),
                num(r.geocv_pct),
                num(r.median),
                num(r.min),
                num(r.max),
            ]);
            rec
        })
        .collect()
}

pub fn write_group_summary_csv(path: &Path, summary: &GroupSummary) -> Result<(), IoError> {
    let mut writer = csv::Writer::from_path(path).map_err(|source| IoError::Csv {
        path: path.display().to_string(),
        source,
    })?;
    let csv_err = |source| IoError::Csv {
        path: path.display().to_string(),
        source,
    };
    writer
        .write_record(group_summary_header(summary))
        .map_err(csv_err)?;
    for rec in group_summary_records(summary) {
        writer.write_record(rec).map_err(csv_err)?;
    }
    writer.flush().map_err(|source| IoError::Write {
        path: path.display().to_string(),
        source,
    })
}

pub fn write_group_summary_json(path: &Path, summary: &GroupSummary) -> Result<(), IoError> {
    let json = serde_json::to_string_pretty(summary)?;
    std::fs::write(path, json).map_err(|source| IoError::Write {
        path: path.display().to_string(),
        source,
    })
}

/// Write a grouped summary as CSV or JSON, chosen by the path's extension.
pub fn write_group_summary(path: &Path, summary: &GroupSummary) -> Result<(), IoError> {
    match crate::output::infer_format(path)? {
        "csv" => write_group_summary_csv(path, summary),
        _ => write_group_summary_json(path, summary),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &str) -> Option<String> {
        Some(v.to_string())
    }

    fn input(
        profile: &str,
        metric: &str,
        estimand: &str,
        status: &str,
        value: Option<f64>,
    ) -> SummaryInput {
        SummaryInput {
            profile_id: profile.into(),
            metric: metric.into(),
            estimand: estimand.into(),
            unit: "ng/mL".into(),
            status: status.into(),
            value,
            flagged: false,
            sensitivity_index: None,
            sensitivity_shift_log: None,
        }
    }

    fn cohort_arm() -> ProfileGroups {
        let ids = ["S1", "S1", "S2", "S3", "S3", "S4"];
        let cols = vec!["COHORT".to_string(), "ARM".to_string()];
        let values = vec![
            vec![s("1"), s("1.0"), s("1"), s("2"), s("2"), s("2")],
            vec![s("A"), s("A"), s("B"), s("A"), s("A"), None],
        ];
        ProfileGroups::from_rows(&ids, &cols, &values).unwrap()
    }

    #[test]
    fn stratum_map_numbers_strata_by_first_appearance_in_batch_order() {
        // Batch order differs from first-seen order of the groups file on purpose.
        let g = cohort_arm();
        let batch = ["S4", "S1", "S3", "S2"];
        let by = vec!["COHORT".to_string()];
        let m = g.stratum_map(&batch, Some(&by)).unwrap();
        assert!(!m.is_pooled());
        assert_eq!(m.columns, vec!["COHORT".to_string()]);
        // S4 and S3 are cohort 2 (first seen), S1 and S2 cohort 1.
        assert_eq!(m.profile_stratum, vec![0, 1, 0, 1]);
        assert_eq!(
            m.labels,
            vec!["COHORT=2".to_string(), "COHORT=1".to_string()]
        );
        assert_eq!(m.members(0), vec![0, 2]);
    }

    #[test]
    fn stratum_map_composite_keys_and_missing_value_is_its_own_level() {
        let g = cohort_arm();
        let batch = ["S1", "S2", "S3", "S4"];
        let m = g.stratum_map(&batch, None).unwrap();
        // (1,A) (1,B) (2,A) (2,missing): four strata, none dropped or merged.
        assert_eq!(m.n_strata(), 4);
        assert_eq!(m.profile_stratum, vec![0, 1, 2, 3]);
        assert_eq!(
            m.labels,
            vec![
                "COHORT=1, ARM=A".to_string(),
                "COHORT=1, ARM=B".to_string(),
                "COHORT=2, ARM=A".to_string(),
                "COHORT=2, ARM=(missing)".to_string(),
            ]
        );
        assert_eq!(m.keys[3], vec![s("2"), None]);
        // "1" and "1.0" were normalised to one value, so S1's rows agree and S1 is one stratum.
        let by = vec!["ARM".to_string(), "COHORT".to_string()];
        let reordered = g.stratum_map(&batch, Some(&by)).unwrap();
        assert_eq!(reordered.labels[0], "ARM=A, COHORT=1");
    }

    #[test]
    fn stratum_map_without_columns_is_pooled_and_rejects_bad_requests() {
        let g = cohort_arm();
        let batch = ["S1", "S2", "S3", "S4"];
        let empty: Vec<String> = Vec::new();
        assert!(g.stratum_map(&batch, Some(&empty)).unwrap().is_pooled());
        assert!(ProfileGroups::none()
            .stratum_map(&batch, None)
            .unwrap()
            .is_pooled());

        let undeclared = vec!["DOSE".to_string()];
        assert!(matches!(
            g.stratum_map(&batch, Some(&undeclared)),
            Err(GroupingError::UndeclaredColumn { .. })
        ));
        let twice = vec!["ARM".to_string(), "ARM".to_string()];
        assert!(matches!(
            g.stratum_map(&batch, Some(&twice)),
            Err(GroupingError::DuplicateColumn(_))
        ));
        // A batch profile with no grouping record is an error, never an invented stratum.
        assert!(matches!(
            g.stratum_map(&["S1", "ghost"], None),
            Err(GroupingError::UnknownProfile(p)) if p == "ghost"
        ));
    }

    #[test]
    fn normalisation_trims_merges_numbers_and_marks_missing() {
        assert_eq!(normalize_group_value(" 10 "), s("10"));
        assert_eq!(normalize_group_value("10.0"), s("10"));
        assert_eq!(normalize_group_value("1e1"), s("10"));
        assert_eq!(normalize_group_value("0.1"), s("0.1"));
        assert_eq!(normalize_group_value("Arm A"), s("Arm A"));
        assert_eq!(normalize_group_value(""), None);
        assert_eq!(normalize_group_value("  "), None);
        assert_eq!(normalize_group_value("NA"), None);
        assert_eq!(normalize_group_value("na"), s("na"));
        assert_eq!(normalize_group_value("inf"), s("inf"));
    }

    #[test]
    fn composite_key_escapes_separator() {
        assert_eq!(composite_profile_key(&["1", "S01"]), "1|S01");
        assert_eq!(composite_profile_key(&["a|b", "c\\d"]), "a\\|b|c\\\\d");
        assert_eq!(composite_profile_key(&["only"]), "only");
    }

    #[test]
    fn profiles_keep_first_seen_order_and_values() {
        let g = cohort_arm();
        assert_eq!(g.profiles(), &["S1", "S2", "S3", "S4"]);
        assert_eq!(g.values_of("S1").unwrap(), &[s("1"), s("A")]);
        assert_eq!(g.values_of("S4").unwrap(), &[s("2"), None]);
        assert_eq!(g.missing_counts(), vec![("ARM".to_string(), 1)]);
        assert_eq!(g.missing_notes().len(), 1);
        let json = serde_json::to_string(&g.group_values("S4")).unwrap();
        assert_eq!(json, r#"{"COHORT":"2","ARM":null}"#);
    }

    #[test]
    fn inconsistent_value_within_profile_is_an_error() {
        let ids = ["S1", "S1", "S2", "S2"];
        let cols = vec!["ARM".to_string()];
        let err = ProfileGroups::from_rows(&ids, &cols, &[vec![s("A"), s("B"), s("A"), s("A")]])
            .unwrap_err();
        match err {
            GroupingError::Inconsistent {
                column, profile, ..
            } => {
                assert_eq!(column, "ARM");
                assert_eq!(profile, "S1");
            }
            other => panic!("unexpected {other:?}"),
        }
        // Missing on one row but present on another is also inconsistent.
        let err = ProfileGroups::from_rows(&ids, &cols, &[vec![s("A"), None, s("A"), s("A")]])
            .unwrap_err();
        assert!(err.to_string().contains("<missing>"), "{err}");
    }

    #[test]
    fn column_names_are_validated() {
        assert_eq!(
            check_group_column_names(&["ARM", "ARM"]),
            Err(GroupingError::DuplicateColumn("ARM".into()))
        );
        assert_eq!(
            check_group_column_names(&["metric"]),
            Err(GroupingError::ReservedColumn("metric".into()))
        );
        assert_eq!(
            check_group_column_names(&["n_profiles"]),
            Err(GroupingError::ReservedColumn("n_profiles".into()))
        );
        assert_eq!(
            check_group_column_names(&[""]),
            Err(GroupingError::EmptyColumnName)
        );
        assert!(check_group_column_names(&["DOSE", "COHORT"]).is_ok());
    }

    #[test]
    fn summary_statistics_match_hand_values() {
        let g = cohort_arm();
        let inputs = vec![
            input("S1", "cmax", "observed_only", "ok", Some(2.0)),
            input("S2", "cmax", "observed_only", "ok", Some(8.0)),
            input("S3", "cmax", "observed_only", "ok", Some(4.0)),
            input("S4", "cmax", "observed_only", "ok", Some(16.0)),
        ];
        let by = vec!["COHORT".to_string()];
        let out = summarize(&inputs, &g, Some(&by)).unwrap();
        assert_eq!(out.group_columns, by);
        assert_eq!(out.rows.len(), 2);
        let r = &out.rows[0];
        assert_eq!(r.group.0, vec![("COHORT".to_string(), s("1"))]);
        assert_eq!((r.n_profiles, r.n_contributing, r.n_positive), (2, 2, 2));
        assert_eq!(r.mean, Some(5.0));
        let sd = (18.0f64).sqrt();
        assert!((r.sd.unwrap() - sd).abs() < 1e-12);
        assert!((r.cv_pct.unwrap() - sd / 5.0 * 100.0).abs() < 1e-10);
        assert!((r.geomean.unwrap() - 4.0).abs() < 1e-12);
        let log_sd = ((8.0f64.ln() - 2.0f64.ln()).powi(2) / 2.0).sqrt();
        assert!(
            (r.geocv_pct.unwrap() - ((log_sd * log_sd).exp() - 1.0).sqrt() * 100.0).abs() < 1e-10
        );
        assert_eq!((r.median, r.min, r.max), (Some(5.0), Some(2.0), Some(8.0)));
    }

    #[test]
    fn full_tuple_and_missing_level() {
        let g = cohort_arm();
        let inputs: Vec<_> = ["S1", "S2", "S3", "S4"]
            .iter()
            .map(|p| input(p, "cmax", "observed_only", "ok", Some(1.0)))
            .collect();
        let out = summarize(&inputs, &g, None).unwrap();
        let tuples: Vec<_> = out.rows.iter().map(|r| r.group.0.clone()).collect();
        assert_eq!(tuples.len(), 4);
        assert_eq!(
            tuples[3],
            vec![("COHORT".to_string(), s("2")), ("ARM".to_string(), None)]
        );
        // Reordered subset.
        let by = vec!["ARM".to_string(), "COHORT".to_string()];
        let out = summarize(&inputs, &g, Some(&by)).unwrap();
        assert_eq!(out.group_columns, by);
        assert_eq!(out.rows[0].group.0[0].0, "ARM");
    }

    #[test]
    fn rows_with_different_unit_labels_are_never_merged() {
        // Unit labels are caller-declared text; a summary row is specific to one label, so
        // values labelled differently are not pooled even for the same metric and group.
        let g = ProfileGroups::none();
        let mut other = input("S2", "cmax", "observed_only", "ok", Some(30.0));
        other.unit = "nmol/L".into();
        let inputs = vec![
            input("S1", "cmax", "observed_only", "ok", Some(10.0)),
            other,
            input("S3", "cmax", "observed_only", "ok", Some(20.0)),
        ];
        let out = summarize(&inputs, &g, None).unwrap();
        assert_eq!(out.rows.len(), 2);
        let ng = out.rows.iter().find(|r| r.unit == "ng/mL").unwrap();
        let nmol = out.rows.iter().find(|r| r.unit == "nmol/L").unwrap();
        assert_eq!((ng.n_contributing, ng.mean), (2, Some(15.0)));
        assert_eq!((nmol.n_contributing, nmol.mean), (1, Some(30.0)));
    }

    #[test]
    fn estimands_and_statuses_are_never_pooled() {
        let g = ProfileGroups::none();
        let mut flagged = input("S2", "lambda_z", "observed_only", "ok", Some(0.2));
        flagged.flagged = true;
        let inputs = vec![
            input("S1", "lambda_z", "observed_only", "ok", Some(0.1)),
            flagged,
            input("S3", "lambda_z", "observed_only", "not_identifiable", None),
            input("S4", "lambda_z", "observed_only", "failed", Some(9.0)),
            input("S5", "lambda_z", "observed_only", "ok", Some(f64::NAN)),
            input("S1", "lambda_z", "model_assisted", "ok", Some(0.5)),
        ];
        let out = summarize(&inputs, &g, None).unwrap();
        assert_eq!(out.rows.len(), 2);
        let obs = &out.rows[0];
        assert_eq!(obs.estimand, "observed_only");
        assert_eq!(
            (
                obs.n_profiles,
                obs.n_contributing,
                obs.n_not_identifiable,
                obs.n_failed,
                obs.n_flagged
            ),
            (5, 2, 1, 2, 1)
        );
        assert!((obs.mean.unwrap() - 0.15).abs() < 1e-12);
        assert_eq!(out.rows[1].estimand, "model_assisted");
        assert_eq!(out.rows[1].mean, Some(0.5));
    }

    #[test]
    fn sensitivity_variants_are_separate_rows() {
        let g = ProfileGroups::none();
        let mut a = input("S1", "auc_last", "multiple_imputation", "ok", Some(1.0));
        a.sensitivity_index = Some(0);
        a.sensitivity_shift_log = Some(0.0);
        let mut b = a.clone();
        b.sensitivity_index = Some(1);
        b.sensitivity_shift_log = Some(0.1);
        b.value = Some(2.0);
        let out = summarize(&[a, b], &g, None).unwrap();
        assert_eq!(out.rows.len(), 2);
        assert_eq!(out.rows[1].sensitivity_index, Some(1));
    }

    #[test]
    fn non_positive_values_leave_geometric_statistics() {
        let g = ProfileGroups::none();
        let inputs = vec![
            input("S1", "auc_last", "observed_only", "ok", Some(0.0)),
            input("S2", "auc_last", "observed_only", "ok", Some(4.0)),
        ];
        let r = &summarize(&inputs, &g, None).unwrap().rows[0];
        assert_eq!((r.n_contributing, r.n_positive), (2, 1));
        assert_eq!(r.geomean, Some(4.0));
        assert_eq!(r.geocv_pct, None);
        assert_eq!(r.mean, Some(2.0));
    }

    #[test]
    fn undeclared_by_column_is_rejected() {
        let g = cohort_arm();
        let inputs = vec![input("S1", "cmax", "observed_only", "ok", Some(1.0))];
        let err = summarize(&inputs, &g, Some(&["SITE".to_string()])).unwrap_err();
        assert!(
            matches!(err, GroupingError::UndeclaredColumn { .. }),
            "{err}"
        );
        let err =
            summarize(&inputs, &ProfileGroups::none(), Some(&["ARM".to_string()])).unwrap_err();
        assert!(err.to_string().contains("declared: none"), "{err}");
        let err = summarize(
            &[input("S9", "cmax", "observed_only", "ok", Some(1.0))],
            &g,
            None,
        )
        .unwrap_err();
        assert_eq!(err, GroupingError::UnknownProfile("S9".into()));
    }

    #[test]
    fn csv_and_json_writers() {
        let g = cohort_arm();
        let inputs: Vec<_> = ["S1", "S4"]
            .iter()
            .map(|p| input(p, "cmax", "observed_only", "ok", Some(1.0)))
            .collect();
        let out = summarize(&inputs, &g, None).unwrap();
        let dir = std::env::temp_dir();
        let csv_path = dir.join(format!("opnca-groups-{}.csv", std::process::id()));
        write_group_summary(&csv_path, &out).unwrap();
        let text = std::fs::read_to_string(&csv_path).unwrap();
        let mut lines = text.lines();
        assert!(lines
            .next()
            .unwrap()
            .starts_with("COHORT,ARM,metric,estimand,"));
        assert!(lines
            .next()
            .unwrap()
            .starts_with("1,A,cmax,observed_only,,,ng/mL,1,1,"));
        assert!(lines.next().unwrap().starts_with("2,,cmax,"));
        std::fs::remove_file(&csv_path).ok();
        let json = serde_json::to_value(&out).unwrap();
        assert_eq!(json["schema_version"], GROUP_SUMMARY_SCHEMA_VERSION);
        assert_eq!(json["rows"][1]["group"]["ARM"], serde_json::Value::Null);
    }

    #[test]
    fn read_profile_groups_from_csv() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("opnca-groups-in-{}.csv", std::process::id()));
        std::fs::write(
            &path,
            "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,COHORT,ARM\n\
             S1,0,0,10,extravascular,1,A\n\
             S1,1,5,10.0,extravascular,1,A\n\
             S2,0,0,20,extravascular,2,NA\n",
        )
        .unwrap();
        let cols = vec!["COHORT".to_string(), "ARM".to_string(), "DOSE".to_string()];
        let g = read_profile_groups(&path, "USUBJID", &cols).unwrap();
        assert_eq!(g.values_of("S1").unwrap(), &[s("1"), s("A"), s("10")]);
        assert_eq!(g.values_of("S2").unwrap(), &[s("2"), None, s("20")]);
        let err = read_profile_groups(&path, "USUBJID", &["SITE".to_string()]).unwrap_err();
        assert!(matches!(err, IoError::MissingColumn { .. }));
        std::fs::remove_file(&path).ok();
    }
}
