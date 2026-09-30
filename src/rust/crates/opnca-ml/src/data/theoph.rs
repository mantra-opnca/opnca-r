use std::collections::HashMap;
use std::path::Path;

use opnca_io::input::{batch_from_columns, RawColumns};
use opnca_types::BatchInput;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::MlError;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TheophDatasetManifest {
    pub source: String,
    pub source_version: String,
    pub sha256: String,
    pub profiles: usize,
    pub observations: usize,
    pub units: String,
}

/// Load a CSV produced by `scripts/extract_theoph.R`. The public data are deliberately
/// not vendored; this function records a checksum of the exact local extraction.
pub fn load_theoph_csv(path: &Path) -> Result<(BatchInput, TheophDatasetManifest), MlError> {
    let bytes = std::fs::read(path)
        .map_err(|error| MlError::Dataset(format!("cannot read {}: {error}", path.display())))?;
    let sha256 = format!("{:x}", Sha256::digest(&bytes));
    let mut reader = csv::Reader::from_reader(bytes.as_slice());
    let headers = reader
        .headers()
        .map_err(|error| MlError::Dataset(error.to_string()))?
        .clone();
    let index = |name: &str| {
        headers
            .iter()
            .position(|header| header.eq_ignore_ascii_case(name))
            .ok_or_else(|| MlError::Dataset(format!("Theoph CSV is missing {name}")))
    };
    let subject = index("Subject")?;
    let weight = index("Wt")?;
    let dose = index("Dose")?;
    let time = index("Time")?;
    let concentration = index("conc")?;
    let mut ids = Vec::new();
    let mut times = Vec::new();
    let mut concentrations = Vec::new();
    let mut doses = Vec::new();
    let mut routes = Vec::new();
    let mut nominal_times = Vec::new();
    let mut subject_positions = HashMap::<String, usize>::new();
    const NOMINAL_SCHEDULE: [f64; 11] = [0.0, 0.25, 0.5, 1.0, 2.0, 3.5, 5.0, 7.0, 9.0, 12.0, 24.0];
    for record in reader.records() {
        let record = record.map_err(|error| MlError::Dataset(error.to_string()))?;
        let id = record[subject].to_string();
        let position = subject_positions.entry(id.clone()).or_default();
        let nominal = NOMINAL_SCHEDULE.get(*position).copied().ok_or_else(|| {
            MlError::Dataset(format!("Theoph subject {id} has more than 11 observations"))
        })?;
        *position += 1;
        ids.push(id);
        times.push(parse(&record[time], "Time")?);
        nominal_times.push(nominal);
        concentrations.push(parse(&record[concentration], "conc")?);
        // `datasets::Theoph` records Dose in mg/kg. The reconstruction contract uses
        // an amount, matching the synthetic training corpus, so convert to total mg.
        doses.push(parse(&record[dose], "Dose")? * parse(&record[weight], "Wt")?);
        routes.push("extravascular".into());
    }
    let observations = ids.len();
    let raw = RawColumns {
        ids,
        actual_time: times.clone(),
        nominal_time: Some(nominal_times),
        concentration: concentrations,
        dose: doses,
        route: routes,
        infusion_duration: None,
        lloq: None,
        blq: None,
        missing: None,
        excluded: None,
        interval: None,
    };
    let mut batch =
        batch_from_columns(&raw).map_err(|error| MlError::Dataset(error.to_string()))?;
    batch.metadata.units.concentration = "mg/L".into();
    batch.metadata.units.time = "h".into();
    batch.metadata.units.dose = "mg".into();
    let manifest = TheophDatasetManifest {
        source: "R datasets::Theoph".into(),
        source_version: "R extraction recorded at evaluation time".into(),
        sha256,
        profiles: batch.concentration.dim().0,
        observations,
        units: "Dose converted from mg/kg * Wt kg to mg; Time h; concentration mg/L".into(),
    };
    Ok((batch, manifest))
}

fn parse(value: &str, name: &str) -> Result<f64, MlError> {
    value
        .trim()
        .parse()
        .map_err(|error| MlError::Dataset(format!("invalid {name} value {value:?}: {error}")))
}

/// Create deterministic external-evaluation folds by hiding internal observations.
/// First and last observations remain context so this does not accidentally turn a
/// held-out concentration check into uncontrolled temporal extrapolation.
pub fn mask_theoph_folds(batch: &BatchInput, folds: usize) -> Result<Vec<BatchInput>, MlError> {
    if folds < 2 {
        return Err(MlError::Dataset(
            "Theoph evaluation requires at least two masking folds".into(),
        ));
    }
    let (profiles, times) = batch.concentration.dim();
    let mut out = Vec::with_capacity(folds);
    for fold in 0..folds {
        let mut masked = batch.clone();
        for profile in 0..profiles {
            let active = (0..times)
                .filter(|&time| !batch.structural[[profile, time]])
                .collect::<Vec<_>>();
            for (position, &time) in active.iter().enumerate() {
                if position > 0 && position + 1 < active.len() && position % folds == fold {
                    masked.observed[[profile, time]] = false;
                    masked.missing[[profile, time]] = true;
                    masked.concentration[[profile, time]] = 0.0;
                }
            }
        }
        out.push(masked);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use ndarray::array;
    use ndarray::Array2;
    use opnca_types::{AxisLayout, BatchMetadata, ProfileId, Route, UnitSpecification};

    use super::*;

    #[test]
    fn loader_converts_dose_to_total_mg_and_assigns_common_nominal_occasions() {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        writeln!(file, "Subject,Wt,Dose,Time,conc").unwrap();
        writeln!(file, "1,70,4,0,0").unwrap();
        writeln!(file, "1,70,4,0.27,2").unwrap();
        let (batch, manifest) = load_theoph_csv(file.path()).unwrap();
        assert_eq!(batch.metadata.dose[[0, 0]], 280.0);
        assert_eq!(batch.metadata.units.dose, "mg");
        assert_eq!(batch.nominal_time.unwrap(), array![[0.0, 0.25]]);
        assert!(manifest.units.contains("mg/kg * Wt kg"));
    }

    #[test]
    fn masking_folds_keep_boundary_context_and_hide_each_internal_point_once() {
        let batch = BatchInput {
            concentration: array![[1.0, 2.0, 3.0, 4.0, 5.0]],
            actual_time: array![[0.0, 1.0, 2.0, 3.0, 4.0]],
            nominal_time: None,
            structural: Array2::from_elem((1, 5), false),
            observed: Array2::from_elem((1, 5), true),
            blq: Array2::from_elem((1, 5), false),
            missing: Array2::from_elem((1, 5), false),
            excluded: Array2::from_elem((1, 5), false),
            lloq: None,
            layout: AxisLayout::DenseRectangular,
            metadata: BatchMetadata {
                profile_ids: vec![ProfileId("1".into())],
                dose: array![[1.0]],
                route: vec![Route::Extravascular],
                infusion_duration: None,
                interval_bounds: None,
                urine: None,
                first_dose_profile_index: None,
                units: UnitSpecification {
                    concentration: "mg/L".into(),
                    time: "h".into(),
                    dose: "mg/kg".into(),
                },
            },
        };
        let folds = mask_theoph_folds(&batch, 3).unwrap();
        assert!(folds.iter().all(|fold| fold.observed[[0, 0]]));
        assert!(folds.iter().all(|fold| fold.observed[[0, 4]]));
        for time in 1..4 {
            assert_eq!(
                folds.iter().filter(|fold| fold.missing[[0, time]]).count(),
                1
            );
        }
    }
}
