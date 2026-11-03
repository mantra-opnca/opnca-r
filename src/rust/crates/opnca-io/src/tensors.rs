//! Portable export of [`AnalysisTensorSnapshot`]s (issue #55): an uncompressed `.npz`
//! of named, non-pickled arrays plus a JSON manifest that carries what an array
//! container cannot — axis meanings, coordinates, units, policies and provenance.
//!
//! The `.npz` is written directly (NPY v1.0 members in a "stored" ZIP) so no extra
//! dependency is needed and the bytes are deterministic. Memory: tensors are
//! serialized one at a time, so the writer's extra peak is a single tensor's bytes on
//! top of the snapshots themselves. Archives that would need ZIP64 (> 4 GiB member or
//! total, > 65 535 members) are rejected rather than written incorrectly.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{BlqPolicy, MissingnessPolicy};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AnalysisTensorSnapshot, AxisDescriptor, BatchInput, ObservationProvenance, SnapshotCoordinates,
    SnapshotMetadata, SnapshotPolicies, SnapshotTensor, TensorData, TensorDtype, TensorSelection,
    TensorStage, ANALYSIS_TENSOR_SCHEMA_VERSION,
};
use serde::Serialize;

use crate::bundle::compute_file_sha256;
use crate::error::IoError;
use crate::grouping::{GroupingError, ProfileGroups};

/// Engine that prepares the `prepared` stage. The two are implemented independently and
/// must export identical snapshots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapshotEngine {
    Tensor,
    Reference,
}

impl SnapshotEngine {
    pub fn label(self) -> &'static str {
        match self {
            SnapshotEngine::Tensor => "tensor",
            SnapshotEngine::Reference => "reference",
        }
    }
}

/// Build the requested snapshot(s) of `batch`, one per stage in `stages` (in that
/// order). Shared by the CLI and the R binding so both surface exactly the same
/// contract.
///
/// An explicit field list is validated against *all* requested stages, then restricted
/// per stage: a prepared-only field (e.g. `usable`) simply contributes nothing to the
/// `input` snapshot instead of failing it.
pub fn snapshots_for(
    batch: &BatchInput,
    stages: &[TensorStage],
    selection: &TensorSelection,
    blq: &BlqPolicy,
    missingness: MissingnessPolicy,
    engine: SnapshotEngine,
) -> Result<Vec<AnalysisTensorSnapshot>, String> {
    selection.validate(stages)?;
    stages
        .iter()
        .map(|&stage| {
            let stage_selection = restrict(selection, stage);
            match stage {
                TensorStage::Input => AnalysisTensorSnapshot::from_input(batch, &stage_selection),
                TensorStage::Prepared => {
                    match engine {
                        SnapshotEngine::Tensor => TensorEngine::new(NdarrayBackend)
                            .prepared_snapshot(batch, blq, missingness, &stage_selection),
                        SnapshotEngine::Reference => {
                            ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics)
                                .prepared_snapshot(batch, blq, missingness, &stage_selection)
                        }
                    }
                }
            }
        })
        .collect()
}

/// The part of `selection` that applies to `stage`.
fn restrict(selection: &TensorSelection, stage: TensorStage) -> TensorSelection {
    if !selection.is_explicit() {
        return TensorSelection::all();
    }
    TensorSelection::only(
        stage
            .known_fields()
            .into_iter()
            .filter(|f| selection.wants(f)),
    )
}

/// Key of a tensor inside the `.npz` (`input__concentration`, `prepared__usable`, ...).
pub fn npz_member_name(stage: &str, field: &str) -> String {
    format!("{stage}__{field}")
}

/// Manifest path beside the archive: `foo.npz` -> `foo.manifest.json`.
pub fn manifest_path_for(npz: &Path) -> PathBuf {
    let stem = npz
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "analysis-tensors".into());
    npz.with_file_name(format!("{stem}.manifest.json"))
}

/// What produced the snapshots; recorded in the manifest only, never in a snapshot,
/// so the two engines' snapshots stay comparable.
#[derive(Debug, Clone)]
pub struct ExportContext {
    pub engine: String,
    pub input_file: Option<PathBuf>,
}

#[derive(Debug, Serialize)]
pub struct ArrayEntry {
    /// Key inside the `.npz` (without the `.npy` suffix numpy strips on load).
    pub name: String,
    pub field: String,
    pub dtype: TensorDtype,
    pub numpy_dtype: &'static str,
    pub axes: Vec<String>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Serialize)]
pub struct SnapshotManifest {
    pub stage: &'static str,
    pub axes: Vec<AxisDescriptor>,
    pub coordinates: SnapshotCoordinates,
    pub arrays: Vec<ArrayEntry>,
    pub metadata: SnapshotMetadata,
    pub policies: Option<SnapshotPolicies>,
    pub observation_provenance: Option<Vec<ObservationProvenance>>,
}

#[derive(Debug, Serialize)]
pub struct ExportManifest {
    pub schema_version: &'static str,
    pub engine: String,
    pub npz_file: String,
    pub input_file: Option<String>,
    pub input_sha256: Option<String>,
    /// Always `"conventional"`: model-assisted (censored-likelihood / imputed) tensors
    /// are not representable in this schema version.
    pub data_basis: &'static str,
    /// Grouping metadata (issue #68), aligned with the snapshots' `profile_id`
    /// coordinate; omitted when no grouping columns are selected. Never part of any
    /// snapshot tensor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub profile_groups: Option<ProfileGroupsManifest>,
    pub snapshots: Vec<SnapshotManifest>,
}

#[derive(Debug, Serialize)]
pub struct ProfileGroupsManifest {
    pub columns: Vec<String>,
    /// `values[p][c]`: profile `p` (in `profile_id` coordinate order), column `c`;
    /// `null` when missing.
    pub values: Vec<Vec<Option<String>>>,
}

fn numpy_dtype(dtype: TensorDtype) -> &'static str {
    match dtype {
        TensorDtype::F64 => "<f8",
        TensorDtype::Bool => "|b1",
    }
}

/// Build the manifest describing `snapshots`, as stored in `npz_file`.
pub fn build_manifest(
    snapshots: &[AnalysisTensorSnapshot],
    npz_file: &str,
    context: &ExportContext,
) -> Result<ExportManifest, IoError> {
    let input_sha256 = context
        .input_file
        .as_deref()
        .map(compute_file_sha256)
        .transpose()?;
    Ok(ExportManifest {
        schema_version: ANALYSIS_TENSOR_SCHEMA_VERSION,
        engine: context.engine.clone(),
        npz_file: npz_file.to_string(),
        input_file: context.input_file.as_ref().map(|p| p.display().to_string()),
        input_sha256,
        data_basis: "conventional",
        profile_groups: None,
        snapshots: snapshots
            .iter()
            .map(|snapshot| SnapshotManifest {
                stage: snapshot.stage.as_str(),
                axes: snapshot.axes.clone(),
                coordinates: snapshot.coordinates.clone(),
                arrays: snapshot
                    .tensors
                    .iter()
                    .map(|t| ArrayEntry {
                        name: npz_member_name(snapshot.stage.as_str(), &t.name),
                        field: t.name.clone(),
                        dtype: t.dtype(),
                        numpy_dtype: numpy_dtype(t.dtype()),
                        axes: t.axes.clone(),
                        shape: t.shape(),
                    })
                    .collect(),
                metadata: snapshot.metadata.clone(),
                policies: snapshot.policies.clone(),
                observation_provenance: snapshot.observation_provenance.clone(),
            })
            .collect(),
    })
}

/// Write `snapshots` to `npz_path` and a manifest beside it; returns the manifest path.
pub fn write_export(
    npz_path: &Path,
    snapshots: &[AnalysisTensorSnapshot],
    context: &ExportContext,
) -> Result<PathBuf, IoError> {
    write_export_grouped(npz_path, snapshots, context, &ProfileGroups::none())
}

/// [`write_export`], recording `groups` in the manifest when any columns are selected.
pub fn write_export_grouped(
    npz_path: &Path,
    snapshots: &[AnalysisTensorSnapshot],
    context: &ExportContext,
    groups: &ProfileGroups,
) -> Result<PathBuf, IoError> {
    if snapshots.iter().all(|s| s.tensors.is_empty()) {
        return Err(IoError::InvalidValue {
            column: "fields".into(),
            row: 0,
            value: String::new(),
            reason: "the selection matched no tensors at the requested stage(s)".into(),
        });
    }
    write_npz(npz_path, snapshots)?;
    let npz_file = npz_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut manifest = build_manifest(snapshots, &npz_file, context)?;
    if !groups.is_empty() {
        let profiles = snapshots
            .first()
            .map(|s| s.coordinates.profile_id.clone())
            .unwrap_or_default();
        let values = profiles
            .iter()
            .map(|p| {
                groups
                    .values_of(p)
                    .map(<[Option<String>]>::to_vec)
                    .ok_or_else(|| GroupingError::UnknownProfile(p.clone()))
            })
            .collect::<Result<Vec<_>, _>>()?;
        manifest.profile_groups = Some(ProfileGroupsManifest {
            columns: groups.columns().to_vec(),
            values,
        });
    }
    let manifest_path = manifest_path_for(npz_path);
    let json = serde_json::to_string_pretty(&manifest)?;
    std::fs::write(&manifest_path, json).map_err(|source| IoError::Write {
        path: manifest_path.display().to_string(),
        source,
    })?;
    Ok(manifest_path)
}

/// Write every tensor of every snapshot as `<stage>__<field>.npy` in an uncompressed
/// ZIP archive.
pub fn write_npz(path: &Path, snapshots: &[AnalysisTensorSnapshot]) -> Result<(), IoError> {
    let write_err = |source: std::io::Error| IoError::Write {
        path: path.display().to_string(),
        source,
    };
    let too_big = |what: &str| IoError::InvalidValue {
        column: "npz".into(),
        row: 0,
        value: what.to_string(),
        reason: "archive would need ZIP64, which this writer does not emit".into(),
    };
    let file = File::create(path).map_err(write_err)?;
    let mut out = BufWriter::new(file);
    let mut offset: u64 = 0;
    let mut central: Vec<CentralEntry> = Vec::new();

    for snapshot in snapshots {
        for tensor in &snapshot.tensors {
            let name = format!(
                "{}.npy",
                npz_member_name(snapshot.stage.as_str(), &tensor.name)
            );
            let bytes = npy_bytes(tensor);
            if bytes.len() as u64 >= u32::MAX as u64 || offset >= u32::MAX as u64 {
                return Err(too_big(&name));
            }
            let entry = CentralEntry {
                name,
                crc: crc32(&bytes),
                size: bytes.len() as u32,
                offset: offset as u32,
            };
            let header = entry.local_header();
            out.write_all(&header).map_err(write_err)?;
            out.write_all(&bytes).map_err(write_err)?;
            offset += header.len() as u64 + bytes.len() as u64;
            central.push(entry);
        }
    }

    if central.len() > u16::MAX as usize || offset >= u32::MAX as u64 {
        return Err(too_big("central directory"));
    }
    let central_start = offset;
    let mut central_len: u64 = 0;
    for entry in &central {
        let record = entry.central_record();
        out.write_all(&record).map_err(write_err)?;
        central_len += record.len() as u64;
    }
    let mut eocd = Vec::with_capacity(22);
    eocd.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes()); // this disk
    eocd.extend_from_slice(&0u16.to_le_bytes()); // central directory disk
    eocd.extend_from_slice(&(central.len() as u16).to_le_bytes());
    eocd.extend_from_slice(&(central.len() as u16).to_le_bytes());
    eocd.extend_from_slice(&(central_len as u32).to_le_bytes());
    eocd.extend_from_slice(&(central_start as u32).to_le_bytes());
    eocd.extend_from_slice(&0u16.to_le_bytes()); // comment length
    out.write_all(&eocd).map_err(write_err)?;
    out.flush().map_err(write_err)
}

struct CentralEntry {
    name: String,
    crc: u32,
    size: u32,
    offset: u32,
}

// Fixed 1980-01-01 00:00 timestamp keeps the archive byte-for-byte reproducible.
const DOS_TIME: u16 = 0;
const DOS_DATE: u16 = (1 << 5) | 1;

impl CentralEntry {
    fn local_header(&self) -> Vec<u8> {
        let mut h = Vec::with_capacity(30 + self.name.len());
        h.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
        h.extend_from_slice(&20u16.to_le_bytes()); // version needed
        h.extend_from_slice(&0u16.to_le_bytes()); // flags
        h.extend_from_slice(&0u16.to_le_bytes()); // method: stored
        h.extend_from_slice(&DOS_TIME.to_le_bytes());
        h.extend_from_slice(&DOS_DATE.to_le_bytes());
        h.extend_from_slice(&self.crc.to_le_bytes());
        h.extend_from_slice(&self.size.to_le_bytes()); // compressed
        h.extend_from_slice(&self.size.to_le_bytes()); // uncompressed
        h.extend_from_slice(&(self.name.len() as u16).to_le_bytes());
        h.extend_from_slice(&0u16.to_le_bytes()); // extra length
        h.extend_from_slice(self.name.as_bytes());
        h
    }

    fn central_record(&self) -> Vec<u8> {
        let mut r = Vec::with_capacity(46 + self.name.len());
        r.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
        r.extend_from_slice(&20u16.to_le_bytes()); // version made by
        r.extend_from_slice(&20u16.to_le_bytes()); // version needed
        r.extend_from_slice(&0u16.to_le_bytes()); // flags
        r.extend_from_slice(&0u16.to_le_bytes()); // method
        r.extend_from_slice(&DOS_TIME.to_le_bytes());
        r.extend_from_slice(&DOS_DATE.to_le_bytes());
        r.extend_from_slice(&self.crc.to_le_bytes());
        r.extend_from_slice(&self.size.to_le_bytes());
        r.extend_from_slice(&self.size.to_le_bytes());
        r.extend_from_slice(&(self.name.len() as u16).to_le_bytes());
        r.extend_from_slice(&0u16.to_le_bytes()); // extra length
        r.extend_from_slice(&0u16.to_le_bytes()); // comment length
        r.extend_from_slice(&0u16.to_le_bytes()); // disk number start
        r.extend_from_slice(&0u16.to_le_bytes()); // internal attributes
        r.extend_from_slice(&0u32.to_le_bytes()); // external attributes
        r.extend_from_slice(&self.offset.to_le_bytes());
        r.extend_from_slice(self.name.as_bytes());
        r
    }
}

/// One tensor as a NumPy `.npy` (format 1.0): C-order, little-endian `f8` or `b1`.
pub fn npy_bytes(tensor: &SnapshotTensor) -> Vec<u8> {
    let shape = tensor.shape();
    let shape_text = match shape.as_slice() {
        [n] => format!("({n},)"),
        dims => format!(
            "({})",
            dims.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    };
    let mut dict = format!(
        "{{'descr': '{}', 'fortran_order': False, 'shape': {shape_text}, }}",
        numpy_dtype(tensor.dtype())
    );
    // magic(6) + version(2) + header-length(2) + dict + '\n' must be a multiple of 64.
    let unpadded = 10 + dict.len() + 1;
    dict.push_str(&" ".repeat((64 - unpadded % 64) % 64));
    dict.push('\n');

    let mut bytes = Vec::with_capacity(10 + dict.len() + tensor.byte_len());
    bytes.extend_from_slice(b"\x93NUMPY\x01\x00");
    bytes.extend_from_slice(&(dict.len() as u16).to_le_bytes());
    bytes.extend_from_slice(dict.as_bytes());
    match &tensor.data {
        // `iter()` walks logical row-major order regardless of the array's memory layout.
        TensorData::F64(a) => a
            .iter()
            .for_each(|v| bytes.extend_from_slice(&v.to_le_bytes())),
        TensorData::Bool(a) => bytes.extend(a.iter().map(|&v| u8::from(v))),
    }
    bytes
}

fn crc32(data: &[u8]) -> u32 {
    static TABLE: std::sync::OnceLock<[u32; 256]> = std::sync::OnceLock::new();
    let table = TABLE.get_or_init(|| {
        let mut table = [0u32; 256];
        for (i, slot) in table.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 {
                    0xEDB8_8320 ^ (c >> 1)
                } else {
                    c >> 1
                };
            }
            *slot = c;
        }
        table
    });
    !data.iter().fold(!0u32, |crc, &b| {
        table[((crc ^ b as u32) & 0xFF) as usize] ^ (crc >> 8)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;
    use opnca_policy::BlqSubstitution;

    #[test]
    fn crc32_matches_the_standard_check_value() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }

    #[test]
    fn npy_header_is_64_byte_aligned_and_describes_shape_and_dtype() {
        let tensor = SnapshotTensor::f64("concentration", array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]);
        let bytes = npy_bytes(&tensor);
        assert_eq!(&bytes[..8], b"\x93NUMPY\x01\x00");
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert_eq!((10 + header_len) % 64, 0);
        let header = std::str::from_utf8(&bytes[10..10 + header_len]).unwrap();
        assert!(header.contains("'descr': '<f8'"));
        assert!(header.contains("'shape': (2, 3)"));
        assert!(header.ends_with('\n'));
        assert_eq!(bytes.len(), 10 + header_len + 6 * 8);
        // Row-major: second row starts at element 3.
        let value = |i: usize| {
            let at = 10 + header_len + i * 8;
            f64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
        };
        assert_eq!(value(3), 4.0);
    }

    #[test]
    fn npy_bool_is_one_byte_per_cell() {
        let tensor = SnapshotTensor::bool("blq", array![[true, false], [false, true]]);
        let bytes = npy_bytes(&tensor);
        let header_len = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
        assert!(std::str::from_utf8(&bytes[10..10 + header_len])
            .unwrap()
            .contains("'descr': '|b1'"));
        assert_eq!(&bytes[10 + header_len..], &[1, 0, 0, 1]);
    }

    #[test]
    fn manifest_path_sits_beside_the_archive() {
        assert_eq!(
            manifest_path_for(Path::new("/tmp/out/analysis-tensors.npz")),
            PathBuf::from("/tmp/out/analysis-tensors.manifest.json")
        );
    }

    fn raw_batch() -> BatchInput {
        let rows: [(&str, f64, f64, bool); 8] = [
            ("B", 4.0, 2.0, false),
            ("B", 0.0, 0.0, true),
            ("B", 1.0, 9.0, false),
            ("B", 2.0, 5.0, false),
            ("A", 0.0, 0.0, false),
            ("A", 1.0, 7.0, false),
            ("A", 2.0, 0.0, true),
            ("A", 4.0, 1.0, false),
        ];
        let raw = crate::input::RawColumns {
            ids: rows.iter().map(|r| r.0.to_string()).collect(),
            actual_time: rows.iter().map(|r| r.1).collect(),
            nominal_time: None,
            concentration: rows.iter().map(|r| r.2).collect(),
            dose: vec![10.0; rows.len()],
            route: vec!["oral".to_string(); rows.len()],
            infusion_duration: None,
            lloq: Some(vec![1.0; rows.len()]),
            blq: Some(rows.iter().map(|r| r.3).collect()),
            missing: None,
            excluded: None,
            interval: None,
        };
        crate::input::batch_from_columns(&raw).unwrap()
    }

    fn policy() -> BlqPolicy {
        BlqPolicy {
            predose: BlqSubstitution::Zero,
            postdose: BlqSubstitution::HalfLloq,
            terminal: BlqSubstitution::Exclude,
        }
    }

    #[test]
    fn snapshots_follow_stage_order_and_keep_first_seen_profile_order() {
        let batch = raw_batch();
        let both = snapshots_for(
            &batch,
            &[TensorStage::Input, TensorStage::Prepared],
            &TensorSelection::all(),
            &policy(),
            MissingnessPolicy::ExcludeAndBridge,
            SnapshotEngine::Tensor,
        )
        .unwrap();
        assert_eq!(both.len(), 2);
        assert_eq!(both[0].stage, TensorStage::Input);
        assert_eq!(both[1].stage, TensorStage::Prepared);
        // `B` appears first in the data, so it stays row 0 (not sorted to the end).
        assert_eq!(both[0].coordinates.profile_id, ["B", "A"]);
        assert_eq!(both[1].coordinates, both[0].coordinates);
    }

    #[test]
    fn prepared_only_fields_do_not_fail_the_input_snapshot() {
        let batch = raw_batch();
        let both = snapshots_for(
            &batch,
            &[TensorStage::Input, TensorStage::Prepared],
            &TensorSelection::only(["usable", "concentration"]),
            &policy(),
            MissingnessPolicy::ExcludeAndBridge,
            SnapshotEngine::Tensor,
        )
        .unwrap();
        let names = |s: &AnalysisTensorSnapshot| {
            s.tensors.iter().map(|t| t.name.clone()).collect::<Vec<_>>()
        };
        assert_eq!(names(&both[0]), ["concentration"]);
        assert_eq!(names(&both[1]), ["concentration", "usable"]);

        let err = snapshots_for(
            &batch,
            &[TensorStage::Input],
            &TensorSelection::only(["usable"]),
            &policy(),
            MissingnessPolicy::ExcludeAndBridge,
            SnapshotEngine::Tensor,
        )
        .unwrap_err();
        assert!(err.contains("unknown tensor field"));
    }

    #[test]
    fn both_engines_give_identical_snapshots() {
        let batch = raw_batch();
        let run = |engine| {
            snapshots_for(
                &batch,
                &[TensorStage::Input, TensorStage::Prepared],
                &TensorSelection::all(),
                &policy(),
                MissingnessPolicy::ExcludeNoBridge,
                engine,
            )
            .unwrap()
        };
        assert_eq!(run(SnapshotEngine::Tensor), run(SnapshotEngine::Reference));
    }
}
