//! Engine-independent analysis-tensor snapshot (issue #55).
//!
//! The snapshot exposes the aligned `[profile, time]` tensors an analysis consumes —
//! concentration, actual time, optional nominal time / LLOQ, and the orthogonal
//! observation-state masks (spec §3.3) — as named, typed, versioned data. It carries no
//! backend allocation details and no kernel intermediates, and a `prepared` snapshot is
//! always a separate value from the `input` snapshot it was derived from.
//!
//! Only conventional (observed-only) data are representable here. Censored-likelihood
//! and multiple-imputation tensors are a different estimand (spec §8.3) and, if they are
//! ever exposed, must be separate stages with their own names rather than a variant of
//! `prepared`.
//!
//! Copy behaviour: [`AnalysisTensorSnapshot::from_input`] and the engines' prepared
//! builders copy *only* the selected fields (one `f64`/`bool` array copy per selected
//! tensor). Fields excluded by a [`TensorSelection`] are never allocated, so peak extra
//! memory is [`AnalysisTensorSnapshot::tensor_bytes`] on top of the source batch.

use std::collections::BTreeSet;

use ndarray::Array2;
use serde::{Deserialize, Serialize};

use crate::{AxisLayout, BatchInput, ObservationProvenance, Route, TensorBool, TensorF64};
use crate::{ProfileId, UnitSpecification};

/// Schema identifier written into every snapshot and manifest.
pub const ANALYSIS_TENSOR_SCHEMA_VERSION: &str = "opnca-analysis-tensors/v1";

/// Names of the axes of every v1 tensor, in dimension order.
pub const PROFILE_AXIS: &str = "profile";
pub const TIME_AXIS: &str = "time";

/// Tensors present at both stages, in their fixed output order.
pub const INPUT_FIELDS: [&str; 9] = [
    "concentration",
    "actual_time",
    "nominal_time",
    "lloq",
    "structural",
    "observed",
    "blq",
    "missing",
    "excluded",
];

/// Derived effective masks, present only in the `prepared` stage, in output order.
///
/// - `usable`: observed, and not structural / BLQ / missing / excluded, i.e. the cells
///   scientific reductions may read.
/// - `barrier`: cells that break an integration/terminal segment under the requested
///   missingness policy (structural padding always; excluded and missing cells only
///   under `exclude-no-bridge`).
/// - `blq_substituted`: cells that were BLQ in the input and had a deterministic
///   substitution value written into `concentration`, so a substituted value cannot be
///   mistaken for an originally quantifiable observation.
pub const DERIVED_FIELDS: [&str; 3] = ["usable", "barrier", "blq_substituted"];

/// Which point in the pipeline a snapshot describes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorStage {
    /// Immediately after parsing/alignment, before BLQ and missingness policies.
    Input,
    /// The exact batch after `apply_conventional_policies`.
    Prepared,
}

impl TensorStage {
    pub fn as_str(self) -> &'static str {
        match self {
            TensorStage::Input => "input",
            TensorStage::Prepared => "prepared",
        }
    }

    /// Field names that can exist at this stage.
    pub fn known_fields(self) -> Vec<&'static str> {
        let mut fields = INPUT_FIELDS.to_vec();
        if self == TensorStage::Prepared {
            fields.extend(DERIVED_FIELDS);
        }
        fields
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TensorDtype {
    F64,
    Bool,
}

impl TensorDtype {
    pub fn bytes_per_element(self) -> usize {
        match self {
            TensorDtype::F64 => 8,
            TensorDtype::Bool => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AxisDescriptor {
    pub name: String,
    pub size: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TensorData {
    F64(TensorF64),
    Bool(TensorBool),
}

/// One named tensor. `axes` names every dimension in order; consumers must not infer
/// the meaning of a dimension from its position.
#[derive(Debug, Clone, PartialEq)]
pub struct SnapshotTensor {
    pub name: String,
    pub axes: Vec<String>,
    pub data: TensorData,
}

impl SnapshotTensor {
    fn new(name: &str, data: TensorData) -> Self {
        Self {
            name: name.to_string(),
            axes: vec![PROFILE_AXIS.to_string(), TIME_AXIS.to_string()],
            data,
        }
    }

    pub fn f64(name: &str, data: TensorF64) -> Self {
        Self::new(name, TensorData::F64(data))
    }

    pub fn bool(name: &str, data: TensorBool) -> Self {
        Self::new(name, TensorData::Bool(data))
    }

    pub fn dtype(&self) -> TensorDtype {
        match self.data {
            TensorData::F64(_) => TensorDtype::F64,
            TensorData::Bool(_) => TensorDtype::Bool,
        }
    }

    pub fn shape(&self) -> Vec<usize> {
        match &self.data {
            TensorData::F64(a) => a.shape().to_vec(),
            TensorData::Bool(a) => a.shape().to_vec(),
        }
    }

    pub fn byte_len(&self) -> usize {
        self.shape().iter().product::<usize>() * self.dtype().bytes_per_element()
    }
}

/// Which fields a caller wants. `all()` selects every field that exists; `only(..)`
/// selects exactly the named fields, and naming an optional tensor the batch does not
/// carry (e.g. `nominal_time` without a nominal-time column) is an error rather than a
/// silent omission.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TensorSelection {
    explicit: Option<BTreeSet<String>>,
}

impl TensorSelection {
    pub fn all() -> Self {
        Self { explicit: None }
    }

    pub fn only<I, S>(fields: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            explicit: Some(fields.into_iter().map(Into::into).collect()),
        }
    }

    pub fn is_explicit(&self) -> bool {
        self.explicit.is_some()
    }

    pub fn wants(&self, field: &str) -> bool {
        self.explicit.as_ref().is_none_or(|set| set.contains(field))
    }

    /// Reject names that exist at none of the requested stages.
    pub fn validate(&self, stages: &[TensorStage]) -> Result<(), String> {
        let Some(set) = &self.explicit else {
            return Ok(());
        };
        let known: BTreeSet<&str> = stages.iter().flat_map(|s| s.known_fields()).collect();
        for name in set {
            if !known.contains(name.as_str()) {
                let mut valid: Vec<&str> = known.iter().copied().collect();
                valid.sort_unstable();
                return Err(format!(
                    "unknown tensor field {name:?} (valid: {})",
                    valid.join(", ")
                ));
            }
        }
        Ok(())
    }

    fn explicitly_wants(&self, field: &str) -> bool {
        self.explicit
            .as_ref()
            .is_some_and(|set| set.contains(field))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotCoordinates {
    /// Profile ids in tensor row order.
    pub profile_id: Vec<String>,
    /// Padded time-position index (the column index of every tensor). A structural
    /// cell keeps its position; it is never compacted away.
    pub time_index: Vec<usize>,
}

/// Conventional policies that produced a `prepared` snapshot, as stable labels.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnapshotPolicies {
    pub blq_predose: String,
    pub blq_postdose: String,
    pub blq_terminal: String,
    pub missingness: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SnapshotMetadata {
    pub units: UnitSpecification,
    pub layout: AxisLayout,
    /// Per profile, in tensor row order.
    pub route: Vec<Route>,
    pub dose: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct AnalysisTensorSnapshot {
    pub schema_version: &'static str,
    pub stage: TensorStage,
    pub axes: Vec<AxisDescriptor>,
    pub coordinates: SnapshotCoordinates,
    /// Fixed order: [`INPUT_FIELDS`] then [`DERIVED_FIELDS`], restricted to the selection.
    pub tensors: Vec<SnapshotTensor>,
    pub metadata: SnapshotMetadata,
    /// `None` for the `input` stage.
    pub policies: Option<SnapshotPolicies>,
    /// Per-profile observation-state counts; `None` for the `input` stage.
    pub observation_provenance: Option<Vec<ObservationProvenance>>,
}

impl AnalysisTensorSnapshot {
    /// Snapshot of the batch as parsed, before any policy touches it.
    pub fn from_input(batch: &BatchInput, selection: &TensorSelection) -> Result<Self, String> {
        Self::assemble(TensorStage::Input, batch, selection, Vec::new(), None, None)
    }

    /// Assemble a snapshot of `batch` at `stage`. `derived` are the stage's effective
    /// masks, already restricted to the selection by the engine that computed them.
    pub fn assemble(
        stage: TensorStage,
        batch: &BatchInput,
        selection: &TensorSelection,
        derived: Vec<SnapshotTensor>,
        policies: Option<SnapshotPolicies>,
        observation_provenance: Option<Vec<ObservationProvenance>>,
    ) -> Result<Self, String> {
        selection.validate(&[stage])?;
        let (n_profiles, n_time) = batch.concentration.dim();

        let mut tensors = Vec::new();
        let mut push_f64 = |name: &str, source: Option<&Array2<f64>>| -> Result<(), String> {
            if !selection.wants(name) {
                return Ok(());
            }
            match source {
                Some(array) => tensors.push(SnapshotTensor::f64(name, array.clone())),
                None if selection.explicitly_wants(name) => {
                    return Err(format!(
                        "tensor field {name:?} was requested but the input does not carry it"
                    ))
                }
                None => {}
            }
            Ok(())
        };
        push_f64("concentration", Some(&batch.concentration))?;
        push_f64("actual_time", Some(&batch.actual_time))?;
        push_f64("nominal_time", batch.nominal_time.as_ref())?;
        push_f64("lloq", batch.lloq.as_ref())?;
        for (name, mask) in [
            ("structural", &batch.structural),
            ("observed", &batch.observed),
            ("blq", &batch.blq),
            ("missing", &batch.missing),
            ("excluded", &batch.excluded),
        ] {
            if selection.wants(name) {
                tensors.push(SnapshotTensor::bool(name, mask.clone()));
            }
        }
        tensors.extend(derived);

        Ok(Self {
            schema_version: ANALYSIS_TENSOR_SCHEMA_VERSION,
            stage,
            axes: vec![
                AxisDescriptor {
                    name: PROFILE_AXIS.into(),
                    size: n_profiles,
                },
                AxisDescriptor {
                    name: TIME_AXIS.into(),
                    size: n_time,
                },
            ],
            coordinates: SnapshotCoordinates {
                profile_id: batch
                    .metadata
                    .profile_ids
                    .iter()
                    .map(|ProfileId(id)| id.clone())
                    .collect(),
                time_index: (0..n_time).collect(),
            },
            tensors,
            metadata: SnapshotMetadata {
                units: batch.metadata.units.clone(),
                layout: batch.layout,
                route: batch.metadata.route.clone(),
                dose: batch.metadata.dose.iter().copied().collect(),
            },
            policies,
            observation_provenance,
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&SnapshotTensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Total bytes held by the selected tensors (the snapshot's extra peak memory).
    pub fn tensor_bytes(&self) -> usize {
        self.tensors.iter().map(SnapshotTensor::byte_len).sum()
    }
}
