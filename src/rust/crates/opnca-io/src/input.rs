//! CSV -> [`BatchInput`] and TOML -> policy construction (spec §13.2, §13.5).
//!
//! [`batch_from_columns`] is the shared "columns -> tensor" boundary: both
//! [`read_csv`] (after parsing a file into column vectors) and, later, the R extendr
//! layer (handed column vectors directly from R) call it. No shared plasma sampling
//! grid is required — `actual_time` is `[profile, T]` and each profile's own row is
//! independent (confirmed from how `opnca-tensor-engine`/`opnca-reference-engine`
//! process rows), so `T` is simply `max(observations per profile)` with shorter
//! profiles padded with `structural = true` filler cells.
//!
//! Each profile's rows are sorted into ascending actual-time order before the dense
//! tensor is built (several backend primitives assume ascending time per profile).
//! Detecting and flagging a genuinely non-increasing *input* order
//! (`QualityFlag::NonIncreasingActualTime`) rather than silently reordering it is
//! deferred — a documented gap, not a silent behavior change hidden from the user.

use std::collections::HashMap;
use std::path::Path;

use ndarray::Array2;
use opnca_likelihood::{CensoredTerminalConfig, LikelihoodCriterion, MultipleImputationConfig};
use opnca_policy::{
    BlqPolicy, BlqSubstitution, CompatibilityMode, IntegrationMethod, IntegrationPolicy,
    MemoryPolicy, MissingnessPolicy, RoutePolicy, TerminalEstimator, TerminalSelectionPolicy,
};
use opnca_types::{AxisLayout, BatchInput, BatchMetadata, ProfileId, Route, UnitSpecification};
use serde::{Deserialize, Serialize};

use crate::error::IoError;

/// Raw CSV columns, one entry per input row, before grouping by profile.
#[derive(Debug, Clone)]
pub struct RawColumns {
    pub ids: Vec<String>,
    pub actual_time: Vec<f64>,
    pub nominal_time: Option<Vec<f64>>,
    pub concentration: Vec<f64>,
    pub dose: Vec<f64>,
    pub route: Vec<String>,
    pub infusion_duration: Option<Vec<f64>>,
    pub lloq: Option<Vec<f64>>,
    pub blq: Option<Vec<bool>>,
    pub missing: Option<Vec<bool>>,
    pub excluded: Option<Vec<bool>>,
    /// Dosing interval (tau) per row; resolved from the profile's retained (non-excluded)
    /// rows, which must agree.
    pub interval: Option<Vec<f64>>,
}

/// Column names to read, matching spec §13.2's own CLI example defaults.
#[derive(Debug, Clone)]
pub struct CsvColumns {
    pub id: String,
    pub actual_time: String,
    pub nominal_time: Option<String>,
    pub concentration: String,
    pub dose: String,
    pub route: String,
    pub infusion_duration: Option<String>,
    pub lloq: Option<String>,
    pub blq: Option<String>,
    pub missing: Option<String>,
    pub excluded: Option<String>,
    pub interval: Option<String>,
}

impl Default for CsvColumns {
    fn default() -> Self {
        Self {
            id: "USUBJID".into(),
            actual_time: "ACTUAL_TIME".into(),
            nominal_time: None,
            concentration: "CONC".into(),
            dose: "DOSE".into(),
            route: "ROUTE".into(),
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
            interval: None,
        }
    }
}

pub fn read_csv(path: &Path, columns: &CsvColumns) -> Result<RawColumns, IoError> {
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

    let id_idx = index_of(&columns.id)?;
    let time_idx = index_of(&columns.actual_time)?;
    let nominal_time_idx = columns.nominal_time.as_deref().map(index_of).transpose()?;
    let conc_idx = index_of(&columns.concentration)?;
    let dose_idx = index_of(&columns.dose)?;
    let route_idx = index_of(&columns.route)?;
    let duration_idx = columns
        .infusion_duration
        .as_deref()
        .map(index_of)
        .transpose()?;
    let lloq_idx = columns.lloq.as_deref().map(index_of).transpose()?;
    let blq_idx = columns.blq.as_deref().map(index_of).transpose()?;
    let missing_idx = columns.missing.as_deref().map(index_of).transpose()?;
    let excluded_idx = columns.excluded.as_deref().map(index_of).transpose()?;
    let interval_idx = columns.interval.as_deref().map(index_of).transpose()?;

    let mut ids = Vec::new();
    let mut actual_time = Vec::new();
    let mut nominal_time = nominal_time_idx.map(|_| Vec::new());
    let mut concentration = Vec::new();
    let mut dose = Vec::new();
    let mut route = Vec::new();
    let mut infusion_duration = duration_idx.map(|_| Vec::new());
    let mut lloq = lloq_idx.map(|_| Vec::new());
    let mut blq = blq_idx.map(|_| Vec::new());
    let mut missing = missing_idx.map(|_| Vec::new());
    let mut excluded = excluded_idx.map(|_| Vec::new());
    let mut interval = interval_idx.map(|_| Vec::new());

    for (row_num, record) in reader.records().enumerate() {
        let record = record.map_err(|source| IoError::Csv {
            path: path.display().to_string(),
            source,
        })?;
        let parse_f64 = |col: &str, idx: usize| -> Result<f64, IoError> {
            let raw = &record[idx];
            raw.trim()
                .parse::<f64>()
                .map_err(|e| IoError::InvalidValue {
                    column: col.to_string(),
                    row: row_num,
                    value: raw.to_string(),
                    reason: e.to_string(),
                })
        };
        // A blank metadata cell on an excluded row is not an error: the row is out of the
        // analysis, so it cannot define (or block) its profile's dose, duration, interval or
        // LLOQ. The batch builder resolves those from the retained rows only. A blank cell on
        // a retained row is still rejected.
        let parse_f64_unless_excluded_blank =
            |col: &str, idx: usize, excluded: bool| -> Result<f64, IoError> {
                if excluded && record[idx].trim().is_empty() {
                    Ok(f64::NAN)
                } else {
                    parse_f64(col, idx)
                }
            };
        let parse_bool = |col: &str, idx: usize| -> Result<bool, IoError> {
            let raw = record[idx].trim().to_ascii_lowercase();
            match raw.as_str() {
                "1" | "true" | "t" | "yes" | "y" => Ok(true),
                "0" | "false" | "f" | "no" | "n" | "" => Ok(false),
                _ => Err(IoError::InvalidValue {
                    column: col.to_string(),
                    row: row_num,
                    value: record[idx].to_string(),
                    reason: "expected boolean (true/false, 1/0, yes/no)".into(),
                }),
            }
        };

        let row_blq = blq_idx
            .map(|idx| parse_bool(columns.blq.as_deref().unwrap_or("BLQ"), idx))
            .transpose()?
            .unwrap_or(false);
        let row_missing = missing_idx
            .map(|idx| parse_bool(columns.missing.as_deref().unwrap_or("MISSING"), idx))
            .transpose()?
            .unwrap_or(false);
        let row_excluded = excluded_idx
            .map(|idx| parse_bool(columns.excluded.as_deref().unwrap_or("EXCLUDED"), idx))
            .transpose()?
            .unwrap_or(false);

        ids.push(record[id_idx].trim().to_string());
        actual_time.push(parse_f64(&columns.actual_time, time_idx)?);
        if let (Some(idx), Some(values)) = (nominal_time_idx, nominal_time.as_mut()) {
            values.push(parse_f64(
                columns.nominal_time.as_deref().unwrap_or("NOMINAL_TIME"),
                idx,
            )?);
        }
        let raw_conc = record[conc_idx].trim();
        if raw_conc.is_empty() && (row_missing || row_blq || row_excluded) {
            concentration.push(0.0);
        } else {
            concentration.push(parse_f64(&columns.concentration, conc_idx)?);
        }
        dose.push(parse_f64_unless_excluded_blank(
            &columns.dose,
            dose_idx,
            row_excluded,
        )?);
        route.push(record[route_idx].trim().to_string());
        if let (Some(idx), Some(values)) = (duration_idx, infusion_duration.as_mut()) {
            values.push(parse_f64_unless_excluded_blank(
                columns
                    .infusion_duration
                    .as_deref()
                    .unwrap_or("INFUSION_DURATION"),
                idx,
                row_excluded,
            )?);
        }
        if let (Some(idx), Some(values)) = (lloq_idx, lloq.as_mut()) {
            values.push(parse_f64_unless_excluded_blank(
                columns.lloq.as_deref().unwrap_or("LLOQ"),
                idx,
                row_excluded,
            )?);
        }
        if let Some(values) = blq.as_mut() {
            values.push(row_blq);
        }
        if let Some(values) = missing.as_mut() {
            values.push(row_missing);
        }
        if let Some(values) = excluded.as_mut() {
            values.push(row_excluded);
        }
        if let (Some(idx), Some(values)) = (interval_idx, interval.as_mut()) {
            values.push(parse_f64_unless_excluded_blank(
                columns.interval.as_deref().unwrap_or("TAU"),
                idx,
                row_excluded,
            )?);
        }
    }

    if ids.is_empty() {
        return Err(IoError::Empty);
    }

    Ok(RawColumns {
        ids,
        actual_time,
        nominal_time,
        concentration,
        dose,
        route,
        infusion_duration,
        lloq,
        blq,
        missing,
        excluded,
        interval,
    })
}

/// Accepted `ROUTE` spellings, shared by every parser in the workspace. Matching ignores
/// case and `-`, `_` and spaces.
pub const ACCEPTED_ROUTES: &str = "iv-bolus (iv, intravenous-bolus, bolus), \
iv-infusion (infusion, intravenous-infusion), extravascular (ev, po, oral)";

/// Parse an administration-route cell. Returns `None` for blank or unrecognised values;
/// there is deliberately no default route.
pub fn parse_route(raw: &str) -> Option<Route> {
    let normalized = raw.to_lowercase().replace(['-', '_', ' '], "");
    match normalized.as_str() {
        "ivbolus" | "intravenousbolus" | "iv" | "bolus" => Some(Route::IntravenousBolus),
        "ivinfusion" | "intravenousinfusion" | "infusion" => Some(Route::IntravenousInfusion),
        "extravascular" | "ev" | "po" | "oral" => Some(Route::Extravascular),
        _ => None,
    }
}

/// Error for a route cell that [`parse_route`] rejected. `row` is the 1-based data row.
pub fn route_error(profile_id: &str, row: usize, raw: &str) -> IoError {
    let reason = if raw.trim().is_empty() {
        format!(
            "ROUTE is required and is read from each profile's first retained (non-excluded) row; profile \
             {profile_id:?} has a blank route. Expected one of {ACCEPTED_ROUTES}"
        )
    } else {
        format!(
            "unrecognised route for profile {profile_id:?} (read from its first retained row). \
             Expected one of {ACCEPTED_ROUTES}"
        )
    };
    IoError::InvalidValue {
        column: "ROUTE".into(),
        row,
        value: raw.to_string(),
        reason,
    }
}

/// Group raw rows by profile id (preserving first-seen order), sort each profile's
/// rows by ascending actual time, and pad to a dense `[profile, T]` batch, labelled with
/// the default units (`ng/mL`, `h`, `mg`).
///
/// This is the compatibility wrapper around [`batch_from_columns_with_units`]; callers whose
/// values are in other consistent units should declare labels there instead.
pub fn batch_from_columns(cols: &RawColumns) -> Result<BatchInput, IoError> {
    batch_from_columns_with_units(cols, &UnitSpecification::default())
}

/// Like [`batch_from_columns`], but labels the batch with caller-declared units (issue #71).
///
/// The labels are display/provenance metadata only: no numeric value is rescaled, nothing is
/// inferred from the data, and both scientific engines receive the same numbers whatever the
/// labels are. They are validated here ([`opnca_types::validate_unit_label`]) and stored in
/// `BatchMetadata.units`, which feeds `input_hash` (not `plan_hash`). Units describe the
/// batch, not an observation tensor, so they are an argument and not a `RawColumns` field.
pub fn batch_from_columns_with_units(
    cols: &RawColumns,
    units: &UnitSpecification,
) -> Result<BatchInput, IoError> {
    batch_from_columns_resolved(cols, units).map(|(batch, _)| batch)
}

/// How a profile's dose, route, infusion duration and interval were resolved.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProfileResolution {
    /// Every row of the profile is excluded: it contributes no data and no metadata. Its
    /// route and dose cells are placeholders that no usable cell can read, and its results
    /// are reported as insufficient data rather than computed.
    pub all_excluded: bool,
    /// 0-based index into the raw columns of the row the metadata was read from (the first
    /// retained row in actual-time order, or the first row of an all-excluded profile).
    pub source_row: usize,
}

/// Like [`batch_from_columns_with_units`], and also reports how each profile's metadata was
/// resolved.
///
/// Dose, route, infusion duration and dosing interval are read from the profile's first
/// **retained** (non-excluded) row in actual-time order, never from an excluded one, so an
/// excluded row (a predose record, a withdrawn sample) cannot block or contaminate a retained
/// profile. As always, only that row is read: whether other rows of a profile state a different
/// value is a data-quality question that `opnca-application` (the `inconsistent_metadata`
/// check) and the R app QC report. A profile whose every row is excluded contributes no data
/// and cannot block other profiles; it is reported through
/// [`ProfileResolution::all_excluded`]. With no excluded rows the result is identical to
/// reading the profile's first row.
pub fn batch_from_columns_resolved(
    cols: &RawColumns,
    units: &UnitSpecification,
) -> Result<(BatchInput, Vec<ProfileResolution>), IoError> {
    let units = units.validated()?;
    let n_rows = cols.ids.len();
    if n_rows == 0 {
        return Err(IoError::Empty);
    }
    let require_len = |column: &str, len: usize| -> Result<(), IoError> {
        if len == n_rows {
            Ok(())
        } else {
            Err(IoError::InvalidValue {
                column: column.into(),
                row: len,
                value: len.to_string(),
                reason: format!("expected {n_rows} rows"),
            })
        }
    };
    require_len("ACTUAL_TIME", cols.actual_time.len())?;
    require_len("CONC", cols.concentration.len())?;
    require_len("DOSE", cols.dose.len())?;
    require_len("ROUTE", cols.route.len())?;
    for (name, values) in [
        ("NOMINAL_TIME", cols.nominal_time.as_ref().map(Vec::len)),
        (
            "INFUSION_DURATION",
            cols.infusion_duration.as_ref().map(Vec::len),
        ),
        ("LLOQ", cols.lloq.as_ref().map(Vec::len)),
        ("BLQ", cols.blq.as_ref().map(Vec::len)),
        ("MISSING", cols.missing.as_ref().map(Vec::len)),
        ("EXCLUDED", cols.excluded.as_ref().map(Vec::len)),
        ("INTERVAL", cols.interval.as_ref().map(Vec::len)),
    ] {
        if let Some(len) = values {
            require_len(name, len)?;
        }
    }
    if let (Some(blq), Some(missing)) = (&cols.blq, &cols.missing) {
        if let Some(row) = (0..n_rows).find(|&i| blq[i] && missing[i]) {
            return Err(IoError::InvalidValue {
                column: "BLQ/MISSING".into(),
                row,
                value: "true/true".into(),
                reason: "a BLQ assay result is not an absent sample".into(),
            });
        }
    }

    let mut order: Vec<&str> = Vec::new();
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (row, id) in cols.ids.iter().enumerate() {
        let entry = groups.entry(id.as_str()).or_insert_with(|| {
            order.push(id.as_str());
            Vec::new()
        });
        entry.push(row);
    }

    let n_profiles = order.len();
    let mut sorted_rows: Vec<Vec<usize>> = Vec::with_capacity(n_profiles);
    for id in &order {
        let mut rows = groups.remove(*id).unwrap();
        rows.sort_by(|&a, &b| cols.actual_time[a].total_cmp(&cols.actual_time[b]));
        sorted_rows.push(rows);
    }
    let n_time = sorted_rows.iter().map(Vec::len).max().unwrap_or(0);

    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut structural = Array2::<bool>::from_elem((n_profiles, n_time), true);
    let mut observed = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut blq = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut missing = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut excluded = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut nominal_time = cols
        .nominal_time
        .as_ref()
        .map(|_| Array2::<f64>::zeros((n_profiles, n_time)));
    let mut lloq_tensor = cols
        .lloq
        .as_ref()
        .map(|_| Array2::<f64>::zeros((n_profiles, n_time)));

    let mut dose = Array2::<f64>::zeros((n_profiles, 1));
    let mut infusion_duration = cols
        .infusion_duration
        .as_ref()
        .map(|_| Array2::<f64>::zeros((n_profiles, 1)));
    let mut interval_bounds = cols
        .interval
        .as_ref()
        .map(|_| Array2::<f64>::zeros((n_profiles, 1)));
    let mut route = Vec::with_capacity(n_profiles);
    let mut profile_ids = Vec::with_capacity(n_profiles);

    let mut resolutions = Vec::with_capacity(n_profiles);
    for (i, rows) in sorted_rows.iter().enumerate() {
        profile_ids.push(ProfileId(order[i].to_string()));
        let is_excluded = |row: usize| cols.excluded.as_ref().is_some_and(|x| x[row]);
        let retained: Vec<usize> = rows.iter().copied().filter(|&r| !is_excluded(r)).collect();
        let all_excluded = retained.is_empty();
        let source = retained.first().copied().unwrap_or(rows[0]);
        dose[[i, 0]] = cols.dose[source];
        if let (Some(values), Some(tensor)) = (&cols.infusion_duration, infusion_duration.as_mut())
        {
            tensor[[i, 0]] = values[source];
        }
        if let (Some(values), Some(tensor)) = (&cols.interval, interval_bounds.as_mut()) {
            tensor[[i, 0]] = values[source];
        }
        let route_of_profile = if all_excluded {
            // No retained row defines the route. Use the first row that parses; otherwise a
            // placeholder that nothing reads (no usable cell, and the profile is reported as
            // insufficient data). There is deliberately no default for a retained profile.
            rows.iter()
                .find_map(|&r| parse_route(&cols.route[r]))
                .unwrap_or(Route::Extravascular)
        } else {
            let raw_route = &cols.route[source];
            parse_route(raw_route).ok_or_else(|| route_error(order[i], source + 1, raw_route))?
        };
        route.push(route_of_profile);
        resolutions.push(ProfileResolution {
            all_excluded,
            source_row: source,
        });

        for (t, &row) in rows.iter().enumerate() {
            actual_time[[i, t]] = cols.actual_time[row];
            concentration[[i, t]] = cols.concentration[row];
            structural[[i, t]] = false;
            let row_blq = cols.blq.as_ref().map(|x| x[row]).unwrap_or(false);
            let row_missing = cols.missing.as_ref().map(|x| x[row]).unwrap_or(false);
            let row_excluded = cols.excluded.as_ref().map(|x| x[row]).unwrap_or(false);
            blq[[i, t]] = row_blq;
            missing[[i, t]] = row_missing;
            excluded[[i, t]] = row_excluded;
            observed[[i, t]] = !row_blq && !row_missing;
            if let (Some(values), Some(tensor)) = (&cols.nominal_time, nominal_time.as_mut()) {
                tensor[[i, t]] = values[row];
            }
            if let (Some(values), Some(tensor)) = (&cols.lloq, lloq_tensor.as_mut()) {
                tensor[[i, t]] = values[row];
            }
        }
        // Padding cells (t >= rows.len()) keep actual_time = 0.0 / concentration = 0.0
        // but stay structural = true, observed = false. They are not genuine missing
        // scheduled samples and never enter provenance as such.
    }

    let batch = BatchInput {
        concentration,
        actual_time,
        nominal_time,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq: lloq_tensor,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids,
            dose,
            route,
            infusion_duration,
            interval_bounds,
            urine: None,
            first_dose_profile_index: None,
            units,
        },
    };
    Ok((batch, resolutions))
}

/// Compute profile count and maximum sampling horizon `(n_profiles, max_t)` from raw columns.
pub fn profile_summary(cols: &RawColumns) -> (usize, usize) {
    if cols.ids.is_empty() {
        return (0, 0);
    }
    let mut order: Vec<&str> = Vec::new();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for id in &cols.ids {
        let entry = counts.entry(id.as_str()).or_insert_with(|| {
            order.push(id.as_str());
            0
        });
        *entry += 1;
    }
    let n_profiles = order.len();
    let max_t = counts.values().copied().max().unwrap_or(0);
    (n_profiles, max_t)
}

/// Stream each raw column chunk one at a time to a closure, avoiding materializing
/// all chunk clones simultaneously in memory.
pub fn for_each_raw_chunk<E, F>(cols: &RawColumns, chunk_size: usize, mut f: F) -> Result<(), E>
where
    F: FnMut(&RawColumns) -> Result<(), E>,
{
    if cols.ids.is_empty() || chunk_size == 0 {
        return Ok(());
    }

    let mut order: Vec<&str> = Vec::new();
    let mut groups: HashMap<&str, Vec<usize>> = HashMap::new();
    for (row, id) in cols.ids.iter().enumerate() {
        let entry = groups.entry(id.as_str()).or_insert_with(|| {
            order.push(id.as_str());
            Vec::new()
        });
        entry.push(row);
    }

    if chunk_size >= order.len() {
        return f(cols);
    }

    for profile_slice in order.chunks(chunk_size) {
        let mut row_indices: Vec<usize> = Vec::new();
        for id in profile_slice {
            row_indices.extend(groups[id].iter().copied());
        }
        row_indices.sort_unstable();

        let slice = RawColumns {
            ids: row_indices.iter().map(|&r| cols.ids[r].clone()).collect(),
            actual_time: row_indices.iter().map(|&r| cols.actual_time[r]).collect(),
            nominal_time: cols
                .nominal_time
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            concentration: row_indices.iter().map(|&r| cols.concentration[r]).collect(),
            dose: row_indices.iter().map(|&r| cols.dose[r]).collect(),
            route: row_indices.iter().map(|&r| cols.route[r].clone()).collect(),
            infusion_duration: cols
                .infusion_duration
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            lloq: cols
                .lloq
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            blq: cols
                .blq
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            missing: cols
                .missing
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            excluded: cols
                .excluded
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
            interval: cols
                .interval
                .as_ref()
                .map(|v| row_indices.iter().map(|&r| v[r]).collect()),
        };
        f(&slice)?;
    }
    Ok(())
}

/// Partition raw column observations into profile-bounded chunks where each chunk
/// contains at most `chunk_size` distinct profiles. Original profile grouping and
/// row sequences within each profile are preserved exactly.
pub fn partition_raw_columns(cols: &RawColumns, chunk_size: usize) -> Vec<RawColumns> {
    let mut chunks = Vec::new();
    let _ = for_each_raw_chunk::<(), _>(cols, chunk_size, |chunk| {
        chunks.push(chunk.clone());
        Ok(())
    });
    chunks
}

/// Convert raw columns into one or more [`BatchInput`] tensors according to the provided
/// [`MemoryPolicy`]; every chunk carries the same declared `units`.
pub fn batch_from_columns_chunked(
    cols: &RawColumns,
    memory_policy: &MemoryPolicy,
    units: &UnitSpecification,
) -> Result<Vec<BatchInput>, IoError> {
    let (n_profiles, max_t) = profile_summary(cols);
    let chunk_size = memory_policy.compute_chunk_size(n_profiles, max_t);
    if chunk_size >= n_profiles {
        Ok(vec![batch_from_columns_with_units(cols, units)?])
    } else {
        let chunks = partition_raw_columns(cols, chunk_size);
        chunks
            .iter()
            .map(|chunk| batch_from_columns_with_units(chunk, units))
            .collect()
    }
}

/// Versioned analysis configuration (spec §13.5), extended with a required top-level
/// `schema_version` (the spec's own example predates the "versioned configuration"
/// deliverable). Phase 7 activates conventional `[blq]`/`[missingness]`; Phase 8 adds
/// `[censored]`, and Phase 9 adds `[imputation]` plus the multiple-imputation policy.
pub const CONFIG_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AnalysisConfig {
    pub schema_version: u32,
    pub engine: EngineSection,
    pub integration: IntegrationSection,
    pub terminal: TerminalSection,
    #[serde(default)]
    pub route: Option<RouteSection>,
    #[serde(default)]
    pub blq: Option<BlqSection>,
    #[serde(default)]
    pub missingness: Option<MissingnessSection>,
    /// Experimental, explicitly labeled censored-lognormal terminal output. `None`
    /// preserves the conventional observed-only behavior.
    #[serde(default)]
    pub censored: Option<CensoredSection>,
    /// Occasion-lognormal multiple imputation. Activated only when
    /// `[missingness].policy = "multiple-imputation"`.
    #[serde(default)]
    pub imputation: Option<ImputationSection>,
    /// Memory allocation and profile chunking settings.
    #[serde(default)]
    pub memory: Option<MemorySection>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EngineSection {
    pub name: String,
    #[serde(default)]
    pub backend: Option<String>,
    #[serde(default = "default_threads")]
    pub threads: usize,
    #[serde(default)]
    pub precision: Option<String>,
    #[serde(default)]
    pub reference_terminal: Option<String>,
}
fn default_threads() -> usize {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct IntegrationSection {
    pub method: String,
    #[serde(default = "default_true")]
    pub bridge_missing: bool,
    #[serde(default = "default_true")]
    pub actual_time_required: bool,
    /// `"trapezoid-on-moment"` (default) or `"exact-piecewise-linear"`; see
    /// [`opnca_policy::AumcLinearRule`].
    #[serde(default = "default_aumc_linear_rule")]
    pub aumc_linear_rule: String,
    /// `"back-extrapolate"` (default) or `"none"`; see [`opnca_policy::IvBolusC0Policy`].
    #[serde(default = "default_iv_bolus_c0")]
    pub iv_bolus_c0: String,
}

fn default_iv_bolus_c0() -> String {
    "back-extrapolate".to_string()
}

fn default_aumc_linear_rule() -> String {
    "trapezoid-on-moment".to_string()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TerminalSection {
    pub min_points: usize,
    #[serde(default)]
    pub adjusted_r2_tolerance: f64,
    #[serde(default)]
    pub exclude_tmax: bool,
    #[serde(default)]
    pub require_positive_lambda: bool,
    #[serde(default)]
    pub min_adjusted_r2: Option<f64>,
    #[serde(default)]
    pub min_half_life_span: Option<f64>,
    #[serde(default)]
    pub max_auc_extrapolated_pct: Option<f64>,
    #[serde(default = "default_estimator")]
    pub estimator: String,
    #[serde(default = "default_compatibility")]
    pub compatibility: String,
}
fn default_true() -> bool {
    true
}
fn default_estimator() -> String {
    "ols".into()
}
fn default_compatibility() -> String {
    "pknca".into()
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RouteSection {
    #[serde(default = "default_true")]
    pub require_identifiable_systemic_volume: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BlqSection {
    pub predose: String,
    pub postdose: String,
    pub terminal: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MissingnessSection {
    pub policy: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CensoredSection {
    #[serde(default = "default_censored_model")]
    pub model: String,
    #[serde(default = "default_true")]
    pub include_observed_only: bool,
    #[serde(default = "default_shortlist_size")]
    pub shortlist_size: usize,
    #[serde(default = "default_tile_size")]
    pub tile_size: usize,
    #[serde(default = "default_min_observed")]
    pub min_observed: usize,
    #[serde(default = "default_true")]
    pub exclude_tmax: bool,
    #[serde(default = "default_true")]
    pub require_negative_ols_slope: bool,
    #[serde(default = "default_likelihood_criterion")]
    pub criterion: String,
    #[serde(default = "default_optimizer_iterations")]
    pub max_iterations: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ImputationSection {
    #[serde(default = "default_imputation_model")]
    pub model: String,
    #[serde(default = "default_true")]
    pub include_observed_only: bool,
    #[serde(default)]
    pub impute_blq: bool,
    #[serde(default = "default_imputation_replicates")]
    pub replicates: usize,
    #[serde(default = "default_imputation_seed")]
    pub seed: u64,
    #[serde(default = "default_imputation_tile_size")]
    pub replicate_tile_size: usize,
    #[serde(default = "default_sensitivity_shifts")]
    pub sensitivity_shifts: Vec<f64>,
    #[serde(default = "default_optimizer_iterations")]
    pub max_iterations: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize, Default)]
pub struct MemorySection {
    /// Maximum working memory target in megabytes. `None` or non-positive / infinite values indicate unlimited memory.
    #[serde(default)]
    pub max_memory_mb: Option<f64>,
    /// Explicit profile chunk size override.
    #[serde(default)]
    pub chunk_size: Option<usize>,
}

impl MemorySection {
    pub fn to_policy(&self) -> MemoryPolicy {
        let max_bytes = match self.max_memory_mb {
            Some(mb) if mb > 0.0 && mb.is_finite() => Some((mb * 1024.0 * 1024.0) as usize),
            _ => None,
        };
        MemoryPolicy {
            max_memory_bytes: max_bytes,
            profile_chunk_size: self.chunk_size,
        }
    }
}

fn default_censored_model() -> String {
    "censored-lognormal".into()
}
fn default_shortlist_size() -> usize {
    4
}
fn default_tile_size() -> usize {
    2
}
fn default_min_observed() -> usize {
    3
}
fn default_likelihood_criterion() -> String {
    "bic".into()
}
fn default_optimizer_iterations() -> usize {
    100
}
fn default_imputation_model() -> String {
    "occasion-lognormal".into()
}
fn default_imputation_replicates() -> usize {
    50
}
fn default_imputation_seed() -> u64 {
    20_260_824
}
fn default_imputation_tile_size() -> usize {
    8
}
fn default_sensitivity_shifts() -> Vec<f64> {
    vec![0.0]
}

pub fn load_config(path: &Path) -> Result<AnalysisConfig, IoError> {
    let raw = std::fs::read_to_string(path).map_err(|source| IoError::Read {
        path: path.display().to_string(),
        source,
    })?;
    let config: AnalysisConfig = toml::from_str(&raw).map_err(|source| IoError::Toml {
        path: path.display().to_string(),
        source,
    })?;
    if config.schema_version != CONFIG_SCHEMA_VERSION {
        return Err(IoError::UnsupportedSchemaVersion {
            found: config.schema_version,
            expected: CONFIG_SCHEMA_VERSION,
        });
    }
    Ok(config)
}

pub fn parse_integration_method(raw: &str) -> Result<IntegrationMethod, IoError> {
    match raw {
        "linear" => Ok(IntegrationMethod::Linear),
        "log-down" => Ok(IntegrationMethod::LogDown),
        "linear-up-log-down" => Ok(IntegrationMethod::LinearUpLogDown),
        other => Err(IoError::InvalidValue {
            column: "integration.method".into(),
            row: 0,
            value: other.into(),
            reason: "expected linear, log-down, or linear-up-log-down".into(),
        }),
    }
}

pub fn parse_aumc_linear_rule(raw: &str) -> Result<opnca_policy::AumcLinearRule, IoError> {
    match raw {
        "trapezoid-on-moment" => Ok(opnca_policy::AumcLinearRule::TrapezoidOnMoment),
        "exact-piecewise-linear" => Ok(opnca_policy::AumcLinearRule::ExactPiecewiseLinear),
        other => Err(IoError::InvalidValue {
            column: "integration.aumc_linear_rule".into(),
            row: 0,
            value: other.into(),
            reason: "expected trapezoid-on-moment or exact-piecewise-linear".into(),
        }),
    }
}

pub fn parse_iv_bolus_c0(raw: &str) -> Result<opnca_policy::IvBolusC0Policy, IoError> {
    match raw {
        "back-extrapolate" => Ok(opnca_policy::IvBolusC0Policy::BackExtrapolate),
        "none" => Ok(opnca_policy::IvBolusC0Policy::None),
        other => Err(IoError::InvalidValue {
            column: "integration.iv_bolus_c0".into(),
            row: 0,
            value: other.into(),
            reason: "expected back-extrapolate or none".into(),
        }),
    }
}

pub fn parse_compatibility(raw: &str) -> Result<CompatibilityMode, IoError> {
    match raw {
        "pknca" => Ok(CompatibilityMode::Pknca),
        "sign-first" => Ok(CompatibilityMode::SignFirst),
        other => Err(IoError::InvalidValue {
            column: "terminal.compatibility".into(),
            row: 0,
            value: other.into(),
            reason: "expected pknca or sign-first".into(),
        }),
    }
}

impl IntegrationSection {
    pub fn to_policy(&self) -> Result<IntegrationPolicy, IoError> {
        Ok(IntegrationPolicy {
            method: parse_integration_method(&self.method)?,
            bridge_missing: self.bridge_missing,
            actual_time_required: self.actual_time_required,
            aumc_linear_rule: parse_aumc_linear_rule(&self.aumc_linear_rule)?,
            iv_bolus_c0: parse_iv_bolus_c0(&self.iv_bolus_c0)?,
        })
    }
}

impl TerminalSection {
    pub fn to_policy(&self) -> Result<TerminalSelectionPolicy, IoError> {
        if self.estimator != "ols" {
            return Err(IoError::InvalidValue {
                column: "terminal.estimator".into(),
                row: 0,
                value: self.estimator.clone(),
                reason: "only \"ols\" is implemented".into(),
            });
        }
        Ok(TerminalSelectionPolicy {
            min_points: self.min_points,
            adjusted_r2_tolerance: self.adjusted_r2_tolerance,
            exclude_tmax: self.exclude_tmax,
            require_positive_lambda: self.require_positive_lambda,
            min_adjusted_r2: self.min_adjusted_r2,
            min_half_life_span: self.min_half_life_span,
            max_auc_extrapolated_pct: self.max_auc_extrapolated_pct,
            estimator: TerminalEstimator::Ols,
            compatibility: parse_compatibility(&self.compatibility)?,
        })
    }
}

impl RouteSection {
    pub fn to_policy(&self) -> RoutePolicy {
        RoutePolicy {
            require_identifiable_systemic_volume: self.require_identifiable_systemic_volume,
        }
    }
}

pub fn parse_blq_substitution(raw: &str) -> Result<BlqSubstitution, IoError> {
    match raw {
        "exclude" => Ok(BlqSubstitution::Exclude),
        "zero" => Ok(BlqSubstitution::Zero),
        "half-lloq" | "lloq/2" => Ok(BlqSubstitution::HalfLloq),
        "lloq-over-sqrt2" | "lloq/sqrt2" => Ok(BlqSubstitution::LloqOverSqrt2),
        other => Err(IoError::InvalidValue {
            column: "blq".into(),
            row: 0,
            value: other.into(),
            reason: "expected exclude, zero, half-lloq, or lloq-over-sqrt2".into(),
        }),
    }
}

impl BlqSection {
    pub fn to_policy(&self) -> Result<BlqPolicy, IoError> {
        Ok(BlqPolicy {
            predose: parse_blq_substitution(&self.predose)?,
            postdose: parse_blq_substitution(&self.postdose)?,
            terminal: parse_blq_substitution(&self.terminal)?,
        })
    }
}

impl MissingnessSection {
    pub fn to_policy(&self) -> Result<MissingnessPolicy, IoError> {
        match self.policy.as_str() {
            "exclude-and-bridge" | "bridge" => Ok(MissingnessPolicy::ExcludeAndBridge),
            "exclude-no-bridge" | "no-bridge" => Ok(MissingnessPolicy::ExcludeNoBridge),
            // The higher-level imputation policy controls completed datasets. This
            // value applies only to the separately retained observed-only comparator.
            "multiple-imputation" => Ok(MissingnessPolicy::ExcludeAndBridge),
            other => Err(IoError::InvalidValue {
                column: "missingness.policy".into(),
                row: 0,
                value: other.into(),
                reason: "expected exclude-and-bridge, exclude-no-bridge, or multiple-imputation"
                    .into(),
            }),
        }
    }
}

impl ImputationSection {
    pub fn to_policy(&self) -> Result<crate::gather::ImputationOutputPolicy, IoError> {
        if self.model != "occasion-lognormal" {
            return Err(IoError::InvalidValue {
                column: "imputation.model".into(),
                row: 0,
                value: self.model.clone(),
                reason: "expected occasion-lognormal".into(),
            });
        }
        let defaults = MultipleImputationConfig::default();
        let config = MultipleImputationConfig {
            replicates: self.replicates,
            seed: self.seed,
            replicate_tile_size: self.replicate_tile_size,
            sensitivity_shifts: self.sensitivity_shifts.clone(),
            optimizer: opnca_likelihood::BoundedOptimizerConfig {
                max_iterations: self.max_iterations,
                ..defaults.optimizer
            },
        };
        config.validate().map_err(|error| IoError::InvalidValue {
            column: "imputation".into(),
            row: 0,
            value: self.model.clone(),
            reason: error.to_string(),
        })?;
        Ok(crate::gather::ImputationOutputPolicy {
            config,
            include_observed_only: self.include_observed_only,
            impute_blq: self.impute_blq,
        })
    }
}

impl CensoredSection {
    pub fn to_policy(&self) -> Result<crate::gather::CensoredOutputPolicy, IoError> {
        if self.model != "censored-lognormal" {
            return Err(IoError::InvalidValue {
                column: "censored.model".into(),
                row: 0,
                value: self.model.clone(),
                reason: "expected censored-lognormal".into(),
            });
        }
        let criterion = match self.criterion.as_str() {
            "aic" => LikelihoodCriterion::Aic,
            "aicc" => LikelihoodCriterion::Aicc,
            "bic" => LikelihoodCriterion::Bic,
            other => {
                return Err(IoError::InvalidValue {
                    column: "censored.criterion".into(),
                    row: 0,
                    value: other.into(),
                    reason: "expected aic, aicc, or bic".into(),
                })
            }
        };
        let defaults = CensoredTerminalConfig::default();
        let config = CensoredTerminalConfig {
            optimizer: opnca_likelihood::BoundedOptimizerConfig {
                max_iterations: self.max_iterations,
                ..defaults.optimizer
            },
            shortlist_size: self.shortlist_size,
            tile_size: self.tile_size,
            min_observed: self.min_observed,
            exclude_tmax: self.exclude_tmax,
            require_negative_ols_slope: self.require_negative_ols_slope,
            criterion,
        };
        Ok(crate::gather::CensoredOutputPolicy {
            config,
            include_observed_only: self.include_observed_only,
        })
    }
}

/// A deterministic monoexponential-decline batch: `n_profiles` profiles, `n_time`
/// evenly spaced time points, no missingness. Shared by `benches/common.rs` and
/// `opnca-cli`'s `benchmark` command (moved here from `benches/common.rs` to avoid
/// duplicating batch-construction logic, per the Phase 6 plan).
pub fn synthetic_batch(n_profiles: usize, n_time: usize) -> BatchInput {
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));

    for i in 0..n_profiles {
        let lambda = 0.15 + 0.01 * (i % 7) as f64;
        for t in 0..n_time {
            let time = t as f64 * 0.5;
            actual_time[[i, t]] = time;
            concentration[[i, t]] = 100.0 * (-lambda * time).exp();
        }
    }

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq: Array2::from_elem((n_profiles, n_time), false),
        missing: Array2::from_elem((n_profiles, n_time), false),
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: None,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), 100.0),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification::default(),
        },
    }
}

/// A deterministic batch of noisy, irregular oral-dose profiles, for benchmarks that
/// should not run on the noiseless declines of [`synthetic_batch`].
///
/// Each of `n_profiles` profiles follows a one-compartment model with first-order
/// absorption (dose 100; absorption rate 1.5, elimination rate 0.15, volume 50, each
/// with log-normal variability between profiles of 0.4, 0.4 and 0.25) and a log-normal
/// error of 0.10. The `n_time` samples span 0 to 24 h at an even nominal spacing, and
/// every sample after the first has its actual time moved by up to a quarter of that
/// spacing, so times stay strictly increasing at any `n_time >= 2`. The concentration
/// at time zero is 0. About 3% of the later samples are marked `missing`, and
/// post-peak samples below the quantification limit (0.05, carried in `lloq`) are
/// marked `blq`; neither mask changes the concentration stored in the cell. The result
/// depends only on the arguments, so repeated runs and different machines agree.
pub fn realistic_batch(n_profiles: usize, n_time: usize, seed: u64) -> BatchInput {
    assert!(
        n_time >= 2,
        "realistic_batch needs at least two samples per profile"
    );
    const DOSE: f64 = 100.0;
    const LLOQ: f64 = 0.05;
    const SPAN: f64 = 24.0;
    const MISSING_PROBABILITY: f64 = 0.03;

    let mut state = (seed ^ 0x517c_c1b7_2722_0a95).max(1);
    let mut uniform = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state as f64) / (u64::MAX as f64)
    };
    // Box-Muller; the first draws of a xorshift stream are discarded below.
    let normal = |u: &mut dyn FnMut() -> f64| {
        let u1 = u().max(1e-12);
        let u2 = u();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    };
    for _ in 0..8 {
        uniform();
    }

    let step = SPAN / (n_time - 1) as f64;
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut blq = Array2::from_elem((n_profiles, n_time), false);
    let mut missing = Array2::from_elem((n_profiles, n_time), false);

    for i in 0..n_profiles {
        let mut ka = 1.5 * (0.4 * normal(&mut uniform)).exp();
        let ke = 0.15 * (0.4 * normal(&mut uniform)).exp();
        let volume = 50.0 * (0.25 * normal(&mut uniform)).exp();
        if (ka - ke).abs() < 1e-3 {
            ka += 0.01;
        }
        let t_peak = (ka / ke).ln() / (ka - ke);
        for j in 0..n_time {
            if j == 0 {
                continue;
            }
            let time = j as f64 * step + 0.25 * step * (2.0 * uniform() - 1.0);
            let model =
                DOSE * ka / (volume * (ka - ke)) * ((-ke * time).exp() - (-ka * time).exp());
            let value = model * (0.10 * normal(&mut uniform)).exp();
            actual_time[[i, j]] = time;
            concentration[[i, j]] = value;
            missing[[i, j]] = uniform() < MISSING_PROBABILITY;
            blq[[i, j]] = time > t_peak && value < LLOQ;
        }
    }

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural: Array2::from_elem((n_profiles, n_time), false),
        observed: Array2::from_elem((n_profiles, n_time), true),
        blq,
        missing,
        excluded: Array2::from_elem((n_profiles, n_time), false),
        lloq: Some(Array2::from_elem((n_profiles, n_time), LLOQ)),
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids: (0..n_profiles)
                .map(|i| ProfileId(format!("P{i}")))
                .collect(),
            dose: Array2::from_elem((n_profiles, 1), DOSE),
            route: vec![Route::Extravascular; n_profiles],
            infusion_duration: None,
            interval_bounds: None,
            urine: None,
            first_dose_profile_index: None,
            units: UnitSpecification::default(),
        },
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn route_aliases_are_accepted_case_and_separator_insensitively() {
        use super::parse_route;
        use opnca_types::Route;
        for v in ["IV", "iv_bolus", "Intravenous Bolus", "bolus"] {
            assert_eq!(parse_route(v), Some(Route::IntravenousBolus), "{v}");
        }
        for v in ["infusion", "IV-Infusion", "intravenous_infusion"] {
            assert_eq!(parse_route(v), Some(Route::IntravenousInfusion), "{v}");
        }
        for v in ["EV", "po", "Oral", "extravascular"] {
            assert_eq!(parse_route(v), Some(Route::Extravascular), "{v}");
        }
        for v in ["", "  ", "intravenous", "sc", "tablet"] {
            assert_eq!(parse_route(v), None, "{v:?}");
        }
    }

    #[test]
    fn route_error_names_profile_row_and_aliases() {
        let msg = super::route_error("S7", 12, "intravenous").to_string();
        assert!(msg.contains("S7") && msg.contains("row 12"), "{msg}");
        assert!(
            msg.contains("intravenous-bolus") && msg.contains("oral"),
            "{msg}"
        );
        let blank = super::route_error("S7", 12, " ").to_string();
        assert!(
            blank.contains("required") && blank.contains("blank"),
            "{blank}"
        );
    }

    use super::*;
    use std::io::Write;

    fn two_profile_columns() -> RawColumns {
        RawColumns {
            ids: vec!["A".into(), "A".into(), "B".into(), "B".into()],
            actual_time: vec![0.0, 1.0, 0.0, 1.0],
            nominal_time: None,
            concentration: vec![10.0, 5.0, 20.0, 8.0],
            dose: vec![100.0; 4],
            route: vec!["extravascular".into(); 4],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
            interval: None,
        }
    }

    #[test]
    fn batch_from_columns_defaults_to_the_historical_labels() {
        let batch = batch_from_columns(&two_profile_columns()).unwrap();
        assert_eq!(batch.metadata.units, UnitSpecification::default());
        let explicit =
            batch_from_columns_with_units(&two_profile_columns(), &UnitSpecification::default())
                .unwrap();
        assert_eq!(explicit.metadata.units, batch.metadata.units);
    }

    #[test]
    fn declared_labels_reach_the_batch_without_touching_numbers() {
        let cols = two_profile_columns();
        let units = UnitSpecification::new(" nmol/L ", "day", "µg/kg").unwrap();
        let custom = batch_from_columns_with_units(&cols, &units).unwrap();
        let default = batch_from_columns(&cols).unwrap();
        assert_eq!(custom.metadata.units.concentration, "nmol/L");
        assert_eq!(custom.metadata.units.time, "day");
        assert_eq!(custom.metadata.units.dose, "µg/kg");
        assert_eq!(custom.concentration, default.concentration);
        assert_eq!(custom.actual_time, default.actual_time);
        assert_eq!(custom.metadata.dose, default.metadata.dose);
    }

    #[test]
    fn invalid_labels_fail_before_any_batch_is_built() {
        let bad = UnitSpecification {
            concentration: "ng/mL".into(),
            time: "  ".into(),
            dose: "mg".into(),
        };
        let err = batch_from_columns_with_units(&two_profile_columns(), &bad).unwrap_err();
        assert!(matches!(err, IoError::Units(_)));
        assert!(err.to_string().contains("time unit label"), "{err}");
    }

    #[test]
    fn chunked_batches_all_carry_the_declared_labels() {
        let mut cols = two_profile_columns();
        for extra in ["C", "D", "E"] {
            cols.ids.extend([extra.to_string(), extra.to_string()]);
            cols.actual_time.extend([0.0, 1.0]);
            cols.concentration.extend([9.0, 4.0]);
            cols.dose.extend([100.0, 100.0]);
            cols.route
                .extend(std::iter::repeat_n("extravascular".to_string(), 2));
        }
        let units = UnitSpecification::new("µg/L", "min", "mg/kg").unwrap();
        let batches =
            batch_from_columns_chunked(&cols, &MemoryPolicy::with_chunk_size(2), &units).unwrap();
        assert!(batches.len() > 1, "expected the input to be split");
        for batch in &batches {
            assert_eq!(batch.metadata.units, units);
        }
        let whole = batch_from_columns_chunked(&cols, &MemoryPolicy::unlimited(), &units).unwrap();
        assert_eq!(whole.len(), 1);
        assert_eq!(whole[0].metadata.units, units);
    }

    #[test]
    fn batch_from_columns_pads_ragged_profiles() {
        let cols = RawColumns {
            ids: vec!["A".into(), "A".into(), "B".into()],
            actual_time: vec![1.0, 0.0, 0.0],
            nominal_time: None,
            concentration: vec![5.0, 10.0, 20.0],
            dose: vec![100.0, 100.0, 50.0],
            route: vec![
                "extravascular".into(),
                "extravascular".into(),
                "iv-bolus".into(),
            ],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
            interval: None,
        };
        let batch = batch_from_columns(&cols).unwrap();
        assert_eq!(batch.concentration.dim(), (2, 2));
        // Profile A's rows must be sorted by ascending actual time.
        assert_eq!(batch.actual_time[[0, 0]], 0.0);
        assert_eq!(batch.concentration[[0, 0]], 10.0);
        assert_eq!(batch.actual_time[[0, 1]], 1.0);
        assert_eq!(batch.concentration[[0, 1]], 5.0);
        // Profile B has only one real observation; the second column is padding.
        assert!(batch.observed[[1, 0]]);
        assert!(!batch.observed[[1, 1]]);
        assert!(batch.structural[[1, 1]]);
        assert!(!batch.missing[[1, 1]]);
        assert_eq!(batch.metadata.route[1], Route::IntravenousBolus);
    }

    #[test]
    fn batch_from_columns_carries_dosing_interval_per_profile() {
        let mut cols = RawColumns {
            ids: vec!["A".into(), "A".into(), "B".into()],
            actual_time: vec![1.0, 0.0, 0.0],
            nominal_time: None,
            concentration: vec![5.0, 10.0, 20.0],
            dose: vec![100.0, 100.0, 50.0],
            route: vec!["extravascular".into(); 3],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: None,
            interval: Some(vec![12.0, 12.0, 24.0]),
        };
        let batch = batch_from_columns(&cols).unwrap();
        let tau = batch.metadata.interval_bounds.expect("interval_bounds set");
        assert_eq!(tau.dim(), (2, 1));
        assert_eq!(tau[[0, 0]], 12.0);
        assert_eq!(tau[[1, 0]], 24.0);

        cols.interval = Some(vec![12.0]);
        assert!(batch_from_columns(&cols).is_err());
        cols.interval = None;
        assert!(batch_from_columns(&cols)
            .unwrap()
            .metadata
            .interval_bounds
            .is_none());
    }

    /// ADaM-style table: S1 has an excluded predose row with blank route and dose; S2 is
    /// fully excluded with no dose and no route; S3 is an ordinary profile.
    fn adam_like() -> RawColumns {
        RawColumns {
            ids: vec![
                "S1".into(),
                "S1".into(),
                "S1".into(),
                "S2".into(),
                "S2".into(),
                "S3".into(),
                "S3".into(),
            ],
            actual_time: vec![-0.25, 1.0, 2.0, 0.0, 1.0, 0.0, 1.0],
            nominal_time: None,
            concentration: vec![0.0, 10.0, 6.0, 0.0, 0.0, 9.0, 5.0],
            dose: vec![f64::NAN, 100.0, 100.0, f64::NAN, f64::NAN, 50.0, 50.0],
            route: vec![
                "".into(),
                "extravascular".into(),
                "extravascular".into(),
                "".into(),
                "".into(),
                "iv-bolus".into(),
                "iv-bolus".into(),
            ],
            infusion_duration: None,
            lloq: None,
            blq: None,
            missing: None,
            excluded: Some(vec![true, false, false, true, true, false, false]),
            interval: None,
        }
    }

    #[test]
    fn metadata_is_resolved_from_retained_rows_not_the_earliest_excluded_row() {
        let (batch, resolution) =
            batch_from_columns_resolved(&adam_like(), &UnitSpecification::default()).unwrap();
        // S1: the excluded predose row (blank route, NaN dose) no longer defines the profile.
        assert_eq!(batch.metadata.dose[[0, 0]], 100.0);
        assert_eq!(batch.metadata.route[0], Route::Extravascular);
        assert_eq!(resolution[0].source_row, 1);
        assert!(!resolution[0].all_excluded);
        // The excluded predose cell stays in the tensor, flagged, at its actual time.
        assert_eq!(batch.actual_time[[0, 0]], -0.25);
        assert!(batch.excluded[[0, 0]]);
        // S2 is fully excluded: reported as such, and it does not block S3.
        assert!(resolution[1].all_excluded);
        assert!(!resolution[2].all_excluded);
        assert_eq!(batch.metadata.dose[[2, 0]], 50.0);
        assert_eq!(batch.metadata.route[2], Route::IntravenousBolus);
    }

    #[test]
    fn only_the_first_retained_row_is_read_and_excluded_rows_never_are() {
        // A later retained row that states a different dose does not change the profile's
        // (that is reported by the application's metadata check, as before).
        let mut cols = adam_like();
        cols.dose[2] = 120.0;
        let (batch, _) = batch_from_columns_resolved(&cols, &UnitSpecification::default()).unwrap();
        assert_eq!(batch.metadata.dose[[0, 0]], 100.0);

        // Whatever an EXCLUDED row says is irrelevant, even an unparseable route.
        let mut cols = adam_like();
        cols.dose[0] = 999.0;
        cols.route[0] = "oral-junk".into();
        let (batch, _) = batch_from_columns_resolved(&cols, &UnitSpecification::default()).unwrap();
        assert_eq!(batch.metadata.dose[[0, 0]], 100.0);
        assert_eq!(batch.metadata.route[0], Route::Extravascular);
    }

    #[test]
    fn blank_later_cells_state_nothing() {
        // Only the first retained row carries the route and dose: the long-standing ADaM-style
        // layout. Later blanks are not read and do not conflict.
        let mut cols = adam_like();
        cols.dose[2] = f64::NAN;
        cols.route[2] = "".into();
        let (batch, _) = batch_from_columns_resolved(&cols, &UnitSpecification::default()).unwrap();
        assert_eq!(batch.metadata.dose[[0, 0]], 100.0);
        assert_eq!(batch.metadata.route[0], Route::Extravascular);
    }

    #[test]
    fn a_retained_profile_with_a_blank_route_still_fails() {
        let mut cols = adam_like();
        cols.route[1] = "".into();
        cols.route[2] = "".into();
        let err = batch_from_columns(&cols).unwrap_err().to_string();
        assert!(err.contains("ROUTE") && err.contains("retained"), "{err}");
    }

    #[test]
    fn no_exclusions_still_reads_the_first_row() {
        let mut cols = adam_like();
        cols.excluded = None;
        cols.dose = vec![100.0, 100.0, 100.0, 7.0, 7.0, 50.0, 50.0];
        cols.route = vec![
            "extravascular".into(),
            "extravascular".into(),
            "extravascular".into(),
            "iv-bolus".into(),
            "iv-bolus".into(),
            "iv-bolus".into(),
            "iv-bolus".into(),
        ];
        let (batch, resolution) =
            batch_from_columns_resolved(&cols, &UnitSpecification::default()).unwrap();
        assert!(resolution.iter().all(|r| !r.all_excluded));
        assert_eq!(batch.metadata.dose[[0, 0]], 100.0);
        assert_eq!(batch.metadata.dose[[1, 0]], 7.0);
    }

    #[test]
    fn read_csv_round_trips_a_small_file() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("opnca-io-test-{}.csv", std::process::id()));
        let mut f = std::fs::File::create(&path).unwrap();
        writeln!(f, "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE").unwrap();
        writeln!(f, "S1,0.0,100.0,100,extravascular").unwrap();
        writeln!(f, "S1,1.0,80.0,100,extravascular").unwrap();
        drop(f);

        let cols = read_csv(&path, &CsvColumns::default()).unwrap();
        let batch = batch_from_columns(&cols).unwrap();
        assert_eq!(batch.concentration.dim(), (1, 2));
        assert_eq!(batch.concentration[[0, 0]], 100.0);

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn config_rejects_unknown_schema_version() {
        let toml_str = r#"
schema_version = 99
[engine]
name = "tensor"
[integration]
method = "linear"
[terminal]
min_points = 3
"#;
        let dir = std::env::temp_dir();
        let path = dir.join(format!("opnca-io-config-test-{}.toml", std::process::id()));
        std::fs::write(&path, toml_str).unwrap();
        let err = load_config(&path).unwrap_err();
        assert!(matches!(err, IoError::UnsupportedSchemaVersion { .. }));
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn censored_config_requires_an_explicit_supported_model() {
        let section = CensoredSection {
            model: "censored-lognormal".into(),
            include_observed_only: true,
            shortlist_size: 5,
            tile_size: 2,
            min_observed: 3,
            exclude_tmax: true,
            require_negative_ols_slope: true,
            criterion: "aicc".into(),
            max_iterations: 77,
        };
        let policy = section.to_policy().unwrap();
        assert!(policy.include_observed_only);
        assert_eq!(policy.config.shortlist_size, 5);
        assert_eq!(policy.config.optimizer.max_iterations, 77);
        assert_eq!(policy.config.criterion, LikelihoodCriterion::Aicc);
    }

    #[test]
    fn imputation_config_preserves_axes_seed_and_memory_bound() {
        let section = ImputationSection {
            model: "occasion-lognormal".into(),
            include_observed_only: true,
            impute_blq: true,
            replicates: 20,
            seed: 12345,
            replicate_tile_size: 3,
            sensitivity_shifts: vec![-0.5, 0.0, 0.5],
            max_iterations: 88,
        };
        let policy = section.to_policy().unwrap();
        assert!(policy.include_observed_only);
        assert!(policy.impute_blq);
        assert_eq!(policy.config.replicates, 20);
        assert_eq!(policy.config.seed, 12345);
        assert_eq!(policy.config.replicate_tile_size, 3);
        assert_eq!(policy.config.sensitivity_shifts, vec![-0.5, 0.0, 0.5]);
        assert_eq!(policy.config.optimizer.max_iterations, 88);
    }
}

#[cfg(test)]
mod realistic_batch_tests {
    use super::realistic_batch;

    #[test]
    fn is_deterministic_per_seed_and_differs_across_seeds() {
        let a = realistic_batch(16, 24, 7);
        let b = realistic_batch(16, 24, 7);
        let c = realistic_batch(16, 24, 8);
        assert_eq!(a.concentration, b.concentration);
        assert_eq!(a.actual_time, b.actual_time);
        assert_eq!(a.missing, b.missing);
        assert_ne!(a.concentration, c.concentration);
    }

    #[test]
    fn times_start_at_zero_increase_strictly_and_span_a_day() {
        for &t in &[2usize, 12, 24, 96, 1536] {
            let batch = realistic_batch(8, t, 1);
            for p in 0..8 {
                assert_eq!(batch.actual_time[[p, 0]], 0.0);
                assert_eq!(batch.concentration[[p, 0]], 0.0);
                for j in 1..t {
                    assert!(
                        batch.actual_time[[p, j]] > batch.actual_time[[p, j - 1]],
                        "t={t}"
                    );
                }
                let last = batch.actual_time[[p, t - 1]];
                assert!(
                    (last - 24.0).abs() <= 0.25 * 24.0 / (t - 1) as f64 + 1e-9,
                    "t={t}"
                );
            }
        }
    }

    #[test]
    fn profiles_rise_then_fall_and_carry_missing_and_blq_samples() {
        let batch = realistic_batch(64, 24, 20_261_012);
        let (n, t) = batch.concentration.dim();
        let mut rising_then_falling = 0;
        for p in 0..n {
            let mut peak = 0;
            for j in 0..t {
                if batch.concentration[[p, j]] > batch.concentration[[p, peak]] {
                    peak = j;
                }
            }
            if peak > 0 && peak < t - 1 {
                rising_then_falling += 1;
            }
            assert!(!batch.missing[[p, 0]] && !batch.blq[[p, 0]]);
        }
        assert!(rising_then_falling >= n * 9 / 10, "{rising_then_falling}");
        let missing = batch.missing.iter().filter(|&&m| m).count() as f64 / (n * (t - 1)) as f64;
        assert!(
            (0.01..0.06).contains(&missing),
            "missing fraction {missing}"
        );
        assert!(batch.blq.iter().any(|&b| b), "no BLQ samples");
        assert!(batch.lloq.is_some());
    }
}
