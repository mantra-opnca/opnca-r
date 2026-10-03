//! Compatibility audits for public event-oriented PK datasets.
//!
//! These audits intentionally stop before creating a [`BatchInput`]. Both supported
//! sources require route/event semantics outside PK-ODE v0's single-dose contract;
//! flattening either source into an oral time-zero profile would be scientifically
//! misleading.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ExternalDatasetCompatibilityAudit {
    pub source: String,
    pub sha256: String,
    pub subjects: usize,
    pub concentration_records: usize,
    pub dose_records: usize,
    pub subjects_with_multiple_doses: usize,
    pub declared_routes: Vec<String>,
    pub dosage_forms: Vec<String>,
    pub suitable_for_pk_ode_v0: bool,
    pub blockers: Vec<String>,
}

pub fn audit_phenobarb_csv(path: &Path) -> Result<ExternalDatasetCompatibilityAudit, MlError> {
    let bytes = read(path)?;
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    let headers = reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let subject = header(&headers, "Subject")?;
    let dose = header(&headers, "dose")?;
    let concentration = header(&headers, "conc")?;
    let mut subjects = BTreeSet::new();
    let mut dose_counts = HashMap::<String, usize>::new();
    let mut concentration_records = 0;
    let mut dose_records = 0;
    for row in reader.records() {
        let row = row.map_err(|error| MlError::Dataset(error.to_string()))?;
        let id = row[subject].to_owned();
        subjects.insert(id.clone());
        if populated(&row[dose]) {
            dose_records += 1;
            *dose_counts.entry(id).or_default() += 1;
        }
        if populated(&row[concentration]) {
            concentration_records += 1;
        }
    }
    let subjects_with_multiple_doses = dose_counts.values().filter(|&&count| count > 1).count();
    Ok(ExternalDatasetCompatibilityAudit {
        source: "R nlme::Phenobarb event data".into(),
        sha256: sha256(&bytes),
        subjects: subjects.len(),
        concentration_records,
        dose_records,
        subjects_with_multiple_doses,
        declared_routes: Vec::new(),
        dosage_forms: Vec::new(),
        suitable_for_pk_ode_v0: false,
        blockers: vec![
            "multiple dose events per subject; PK-ODE v0 supports one dose at time zero".into(),
            "the dataset does not carry an explicit administration route".into(),
            "event rows and concentration rows must remain distinct".into(),
        ],
    })
}

pub fn audit_admiral_pk_csv(
    pc_path: &Path,
    ex_path: &Path,
) -> Result<ExternalDatasetCompatibilityAudit, MlError> {
    let pc_bytes = read(pc_path)?;
    let ex_bytes = read(ex_path)?;
    let mut pc_reader = csv::Reader::from_reader(pc_bytes.as_slice());
    let pc_headers = pc_reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let pc_subject = header(&pc_headers, "USUBJID")?;
    let pc_result = header(&pc_headers, "PCSTRESC")?;
    let mut subjects = BTreeSet::new();
    let mut concentration_records = 0;
    for row in pc_reader.records() {
        let row = row.map_err(|error| MlError::Dataset(error.to_string()))?;
        subjects.insert(row[pc_subject].to_owned());
        if populated(&row[pc_result]) {
            concentration_records += 1;
        }
    }

    let mut ex_reader = csv::Reader::from_reader(ex_bytes.as_slice());
    let ex_headers = ex_reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let ex_subject = header(&ex_headers, "USUBJID")?;
    let ex_dose = header(&ex_headers, "EXDOSE")?;
    let ex_route = header(&ex_headers, "EXROUTE")?;
    let ex_form = header(&ex_headers, "EXDOSFRM")?;
    let mut dose_counts = HashMap::<String, usize>::new();
    let mut dose_records = 0;
    let mut routes = BTreeSet::new();
    let mut forms = BTreeSet::new();
    for row in ex_reader.records() {
        let row = row.map_err(|error| MlError::Dataset(error.to_string()))?;
        let id = row[ex_subject].to_owned();
        subjects.insert(id.clone());
        let positive_dose = row[ex_dose]
            .trim()
            .parse::<f64>()
            .is_ok_and(|value| value > 0.0);
        if positive_dose {
            dose_records += 1;
            *dose_counts.entry(id).or_default() += 1;
        }
        if populated(&row[ex_route]) {
            routes.insert(row[ex_route].to_owned());
        }
        if populated(&row[ex_form]) {
            forms.insert(row[ex_form].to_owned());
        }
    }
    let subjects_with_multiple_doses = dose_counts.values().filter(|&&count| count > 1).count();
    let mut digest = Sha256::new();
    digest.update(&pc_bytes);
    digest.update([0]);
    digest.update(&ex_bytes);
    Ok(ExternalDatasetCompatibilityAudit {
        source: "pharmaversesdtm PC/EX used by the admiral ADPC/ADNCA example".into(),
        sha256: format!("{:x}", digest.finalize()),
        subjects: subjects.len(),
        concentration_records,
        dose_records,
        subjects_with_multiple_doses,
        declared_routes: routes.into_iter().collect(),
        dosage_forms: forms.into_iter().collect(),
        suitable_for_pk_ode_v0: false,
        blockers: vec![
            "the public PK example uses repeated transdermal patch exposure".into(),
            "PK-ODE v0 has no transdermal input operator or patch on/off event sequence".into(),
            "ADPC occasion derivation must preserve dose, BLQ, analyte, and relative-time semantics".into(),
        ],
    })
}

/// Extract single-dose profiles (first dosing occasion) from Admiral SDTM PC and EX datasets.
pub fn extract_admiral_single_dose_batch(
    pc_path: &Path,
    ex_path: &Path,
) -> Result<opnca_types::BatchInput, MlError> {
    let pc_bytes = read(pc_path)?;
    let ex_bytes = read(ex_path)?;

    let mut ex_reader = csv::Reader::from_reader(ex_bytes.as_slice());
    let ex_headers = ex_reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let ex_subject = header(&ex_headers, "USUBJID")?;
    let ex_dose = header(&ex_headers, "EXDOSE")?;
    let ex_route_col = headers_find(&ex_headers, &["EXROUTE", "ROUTE"]);
    let ex_visit_col = headers_find(&ex_headers, &["VISITNUM", "VISIT", "OCCASION"]);

    // Map each subject to their first positive dose, route, and visit/occasion
    let mut subject_doses = HashMap::<String, (f64, String, Option<String>)>::new();
    for row in ex_reader.records() {
        let row = row.map_err(|error| MlError::Dataset(error.to_string()))?;
        let id = row[ex_subject].trim().to_string();
        if let Ok(dose_val) = row[ex_dose].trim().parse::<f64>() {
            if dose_val > 0.0 && !subject_doses.contains_key(&id) {
                let route_str = match ex_route_col {
                    Some(idx) => row[idx].trim(),
                    None => {
                        return Err(MlError::Dataset(format!(
                            "EX has no EXROUTE/ROUTE column, so the route of subject {id:?} \
                             is unknown. Expected one of {}",
                            opnca_io::input::ACCEPTED_ROUTES
                        )))
                    }
                };
                let canonical_route = match opnca_io::input::parse_route(route_str) {
                    Some(opnca_types::Route::IntravenousBolus) => "intravenous_bolus",
                    Some(opnca_types::Route::IntravenousInfusion) => "intravenous_infusion",
                    Some(opnca_types::Route::Extravascular) => "extravascular",
                    None => {
                        return Err(MlError::Dataset(format!(
                            "unrecognised EXROUTE {route_str:?} for subject {id:?}; expected \
                             one of {}",
                            opnca_io::input::ACCEPTED_ROUTES
                        )))
                    }
                }
                .to_string();
                let visit_str = ex_visit_col.map(|idx| row[idx].trim().to_string());
                subject_doses.insert(id, (dose_val, canonical_route, visit_str));
            }
        }
    }

    let mut pc_reader = csv::Reader::from_reader(pc_bytes.as_slice());
    let pc_headers = pc_reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let pc_subject = header(&pc_headers, "USUBJID")?;
    let pc_conc_col = headers_find(&pc_headers, &["PCSTRESN", "PCSTRESC", "CONC", "AVAL"])
        .ok_or_else(|| MlError::Dataset("PC dataset missing concentration column".into()))?;
    let pc_time_col = headers_find(
        &pc_headers,
        &["PCTPTNUM", "PCELTM", "TIME", "ATPTN", "NFRLT"],
    )
    .ok_or_else(|| MlError::Dataset("PC dataset missing time column".into()))?;
    let pc_visit_col = headers_find(&pc_headers, &["VISITNUM", "VISIT", "OCCASION"]);
    let pc_spec_col = headers_find(&pc_headers, &["PCSPEC", "SPEC"]);

    let mut ids = Vec::new();
    let mut times = Vec::new();
    let mut concentrations = Vec::new();
    let mut doses = Vec::new();
    let mut routes = Vec::new();
    let mut durations = Vec::new();

    for row in pc_reader.records() {
        let row = row.map_err(|error| MlError::Dataset(error.to_string()))?;
        let id = row[pc_subject].trim().to_string();
        if let Some((dose_val, route_str, target_visit)) = subject_doses.get(&id) {
            if let Some(col) = pc_spec_col {
                let spec = row[col].trim();
                if !spec.is_empty() && !spec.eq_ignore_ascii_case("PLASMA") {
                    continue;
                }
            }
            let is_matching_occasion = match (target_visit, pc_visit_col) {
                (Some(expected), Some(col)) => {
                    let v = row[col].trim();
                    v.eq_ignore_ascii_case(expected)
                }
                _ => true,
            };
            if !is_matching_occasion {
                continue;
            }
            let conc_str = row[pc_conc_col].trim();
            let time_str = row[pc_time_col].trim();

            let conc_val =
                if conc_str.contains("BLQ") || conc_str.starts_with('<') || conc_str.is_empty() {
                    0.0
                } else if let Ok(val) = conc_str.parse::<f64>() {
                    val.max(0.0)
                } else {
                    continue;
                };

            if let Ok(time_val) = time_str.parse::<f64>() {
                let actual_t = time_val.max(0.0);
                ids.push(id);
                times.push(actual_t);
                concentrations.push(conc_val);
                doses.push(*dose_val);
                routes.push(route_str.clone());
                // In CDISC Pilot 01, single-dose transdermal patch is applied for an 8.0h window
                let duration_val = if route_str.eq_ignore_ascii_case("transdermal")
                    || route_str.eq_ignore_ascii_case("extravascular")
                {
                    8.0
                } else {
                    0.0
                };
                durations.push(duration_val);
            }
        }
    }

    if ids.is_empty() {
        return Err(MlError::Dataset(
            "no matching single-dose PC/EX observations found".into(),
        ));
    }

    let raw = opnca_io::input::RawColumns {
        ids,
        actual_time: times,
        nominal_time: None,
        concentration: concentrations,
        dose: doses,
        route: routes,
        infusion_duration: Some(durations),
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
        interval: None,
    };
    let batch = opnca_io::input::batch_from_columns(&raw)
        .map_err(|error| MlError::Dataset(error.to_string()))?;
    Ok(batch)
}

fn headers_find(headers: &csv::StringRecord, candidates: &[&str]) -> Option<usize> {
    for candidate in candidates {
        if let Some(pos) = headers
            .iter()
            .position(|h| h.eq_ignore_ascii_case(candidate))
        {
            return Some(pos);
        }
    }
    None
}

fn read(path: &Path) -> Result<Vec<u8>, MlError> {
    std::fs::read(path)
        .map_err(|error| MlError::Dataset(format!("cannot read {}: {error}", path.display())))
}

fn header(headers: &csv::StringRecord, name: &str) -> Result<usize, MlError> {
    headers
        .iter()
        .position(|header| header.eq_ignore_ascii_case(name))
        .ok_or_else(|| MlError::Dataset(format!("external dataset CSV is missing {name}")))
}

fn populated(value: &str) -> bool {
    let value = value.trim();
    !value.is_empty() && !value.eq_ignore_ascii_case("NA")
}

fn sha256(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    #[test]
    fn phenobarb_audit_retains_event_structure_and_rejects_v0() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "Subject,Wt,time,dose,conc").unwrap();
        writeln!(file, "1,1.4,0,25,").unwrap();
        writeln!(file, "1,1.4,2,,17.3").unwrap();
        writeln!(file, "1,1.4,12.5,3.5,").unwrap();
        let audit = audit_phenobarb_csv(file.path()).unwrap();
        assert_eq!(audit.subjects, 1);
        assert_eq!(audit.dose_records, 2);
        assert_eq!(audit.concentration_records, 1);
        assert_eq!(audit.subjects_with_multiple_doses, 1);
        assert!(!audit.suitable_for_pk_ode_v0);
    }

    #[test]
    fn admiral_audit_detects_transdermal_patch_semantics() {
        let mut pc = tempfile::NamedTempFile::new().unwrap();
        writeln!(pc, "USUBJID,PCSTRESC").unwrap();
        writeln!(pc, "01-1,0.25").unwrap();
        let mut ex = tempfile::NamedTempFile::new().unwrap();
        writeln!(ex, "USUBJID,EXDOSE,EXROUTE,EXDOSFRM").unwrap();
        writeln!(ex, "01-1,54,TRANSDERMAL,PATCH").unwrap();
        writeln!(ex, "01-1,81,TRANSDERMAL,PATCH").unwrap();
        let audit = audit_admiral_pk_csv(pc.path(), ex.path()).unwrap();
        assert_eq!(audit.declared_routes, ["TRANSDERMAL"]);
        assert_eq!(audit.dosage_forms, ["PATCH"]);
        assert_eq!(audit.subjects_with_multiple_doses, 1);
        assert!(!audit.suitable_for_pk_ode_v0);
    }

    #[test]
    fn extract_admiral_single_dose_batch_parses_first_occasion() {
        let mut ex = tempfile::NamedTempFile::new().unwrap();
        writeln!(ex, "USUBJID,EXDOSE,EXROUTE,EXDOSFRM,VISITNUM").unwrap();
        writeln!(ex, "01-1,50.0,ORAL,TABLET,1").unwrap();
        writeln!(ex, "01-1,50.0,ORAL,TABLET,2").unwrap();
        writeln!(ex, "01-2,100.0,IV,SOLUTION,1").unwrap();

        let mut pc = tempfile::NamedTempFile::new().unwrap();
        writeln!(pc, "USUBJID,PCSTRESN,PCTPTNUM,VISITNUM").unwrap();
        writeln!(pc, "01-1,0.0,0.0,1").unwrap();
        writeln!(pc, "01-1,12.5,1.0,1").unwrap();
        writeln!(pc, "01-1,8.0,4.0,1").unwrap();
        writeln!(pc, "01-1,25.0,1.0,2").unwrap(); // Should be skipped (visit 2)
        writeln!(pc, "01-2,50.0,0.0,1").unwrap();
        writeln!(pc, "01-2,20.0,2.0,1").unwrap();

        let batch = extract_admiral_single_dose_batch(pc.path(), ex.path()).unwrap();
        assert_eq!(batch.concentration.dim().0, 2); // 2 subjects
        assert_eq!(batch.metadata.dose.dim().0, 2);
    }
}
