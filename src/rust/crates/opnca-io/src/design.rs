//! Loading and validating user-declared custom crossover/comparative-bioavailability
//! designs from YAML.
//!
//! The reader deliberately tolerates (ignores) fields it doesn't need — `subjects`,
//! `dosing`, `washout_hours`, `sampling`, `dropout`, `missing_samples`, `allocation` —
//! so that a `StudyDesign` YAML file authored for a simulation tool (e.g. the sibling
//! `miepower` project's design schema: `schema_version`, `name`, `treatments`,
//! `sequences: [{name, treatments, allocation}]`) can be pointed at directly for
//! real-data bioequivalence analysis without editing it. `reference_treatment` is the
//! one opnca-specific addition; when absent it defaults to the first declared
//! treatment, matching the convention of always listing the reference first.

use std::collections::HashSet;
use std::path::Path;

use serde::Deserialize;

use opnca_types::{CustomCrossoverDesign, CustomDesignSequence};

use crate::error::IoError;

#[derive(Debug, Deserialize)]
struct DesignFileSequence {
    name: String,
    treatments: Vec<String>,
    #[serde(default)]
    #[allow(dead_code)]
    allocation: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct DesignFile {
    #[serde(default)]
    #[allow(dead_code)]
    schema_version: Option<String>,
    name: String,
    treatments: Vec<String>,
    #[serde(default)]
    reference_treatment: Option<String>,
    sequences: Vec<DesignFileSequence>,
}

/// Loads and validates a custom crossover design description from a YAML file.
pub fn load_custom_design(path: &Path) -> Result<CustomCrossoverDesign, IoError> {
    let text = std::fs::read_to_string(path).map_err(|source| IoError::Read {
        path: path.display().to_string(),
        source,
    })?;
    let raw: DesignFile = serde_yaml::from_str(&text).map_err(|source| IoError::Yaml {
        path: path.display().to_string(),
        source,
    })?;
    validate_design_file(path, raw)
}

fn validate_design_file(path: &Path, raw: DesignFile) -> Result<CustomCrossoverDesign, IoError> {
    let invalid = |reason: String| IoError::InvalidDesign {
        path: path.display().to_string(),
        reason,
    };

    if raw.treatments.is_empty() {
        return Err(invalid(
            "`treatments` must list at least one treatment code".into(),
        ));
    }
    let mut seen_treatments = HashSet::new();
    for t in &raw.treatments {
        if t.trim().is_empty() {
            return Err(invalid("treatment codes cannot be empty".into()));
        }
        if !seen_treatments.insert(t.clone()) {
            return Err(invalid(format!("duplicate treatment code {t:?}")));
        }
    }

    let reference_treatment = raw
        .reference_treatment
        .clone()
        .unwrap_or_else(|| raw.treatments[0].clone());
    if !raw.treatments.contains(&reference_treatment) {
        return Err(invalid(format!(
            "reference_treatment {reference_treatment:?} is not among the declared treatments {:?}",
            raw.treatments
        )));
    }

    if raw.sequences.is_empty() {
        return Err(invalid(
            "`sequences` must declare at least one sequence".into(),
        ));
    }
    let mut seen_sequence_names = HashSet::new();
    let mut sequences = Vec::with_capacity(raw.sequences.len());
    for seq in raw.sequences {
        if !seen_sequence_names.insert(seq.name.clone()) {
            return Err(invalid(format!("duplicate sequence name {:?}", seq.name)));
        }
        if seq.treatments.is_empty() {
            return Err(invalid(format!(
                "sequence {:?} declares no treatments",
                seq.name
            )));
        }
        for t in &seq.treatments {
            if !raw.treatments.contains(t) {
                return Err(invalid(format!(
                    "sequence {:?} references undeclared treatment {t:?}",
                    seq.name
                )));
            }
        }
        sequences.push(CustomDesignSequence {
            name: seq.name,
            treatments: seq.treatments,
        });
    }

    Ok(CustomCrossoverDesign {
        name: raw.name,
        treatments: raw.treatments,
        reference_treatment,
        sequences,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_temp_yaml(contents: &str) -> tempfile::NamedTempFile {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(contents.as_bytes()).unwrap();
        file
    }

    #[test]
    fn loads_a_minimal_custom_design() {
        let file = write_temp_yaml(
            r#"
schema_version: "1"
name: partial_replicate_3seq
treatments: [R, T]
sequences:
  - name: TRR
    treatments: [T, R, R]
  - name: RTR
    treatments: [R, T, R]
  - name: RRT
    treatments: [R, R, T]
"#,
        );
        let design = load_custom_design(file.path()).unwrap();
        assert_eq!(design.reference_treatment, "R");
        assert_eq!(design.sequences.len(), 3);
        assert_eq!(design.sequences[0].treatments, vec!["T", "R", "R"]);
    }

    #[test]
    fn tolerates_unknown_miepower_simulation_fields() {
        let file = write_temp_yaml(
            r#"
schema_version: "1"
name: crossover_2x2
treatments: [R, T]
sequences:
  - name: RT
    treatments: [R, T]
    allocation: 0.5
  - name: TR
    treatments: [T, R]
    allocation: 0.5
subjects: 24
dosing:
  amount: 100
washout_hours: 168
sampling:
  times: [0.25, 0.5, 1, 2, 4, 8, 12, 24]
dropout:
  probability_per_period: 0.05
missing_samples:
  probability: 0.02
"#,
        );
        let design = load_custom_design(file.path()).unwrap();
        assert_eq!(design.treatments, vec!["R", "T"]);
        assert_eq!(design.sequences.len(), 2);
    }

    #[test]
    fn explicit_reference_treatment_overrides_first_listed() {
        let file = write_temp_yaml(
            r#"
name: custom_unbalanced
treatments: [R, T, X]
reference_treatment: R
sequences:
  - name: RTX
    treatments: [R, T, X]
  - name: XTR
    treatments: [X, T, R]
"#,
        );
        let design = load_custom_design(file.path()).unwrap();
        assert_eq!(design.reference_treatment, "R");
        assert_eq!(design.treatments, vec!["R", "T", "X"]);
    }

    #[test]
    fn rejects_sequence_referencing_unknown_treatment() {
        let file = write_temp_yaml(
            r#"
name: bad
treatments: [R, T]
sequences:
  - name: RTX
    treatments: [R, T, X]
"#,
        );
        assert!(load_custom_design(file.path()).is_err());
    }

    #[test]
    fn rejects_duplicate_sequence_names() {
        let file = write_temp_yaml(
            r#"
name: bad
treatments: [R, T]
sequences:
  - name: RT
    treatments: [R, T]
  - name: RT
    treatments: [T, R]
"#,
        );
        assert!(load_custom_design(file.path()).is_err());
    }
}
