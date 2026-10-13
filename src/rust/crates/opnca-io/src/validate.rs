//! `opnca validate` support (spec §13.4): a built-in tensor-vs-reference differential
//! battery (reusing `opnca-validation::strategies`, Layer 2 of spec §14.1) plus a
//! JSON-fixture runner for closed-form fixtures (Layer 1, `validation/analytical/`)
//! and independently generated PKNCA comparator fixtures (Layer 3,
//! `validation/pknca-fixtures/`, each with an adjacent R generation script that is
//! the only place PKNCA is ever executed).

use std::path::Path;

use ndarray::Array2;
use opnca_backend_ndarray::NdarrayBackend;
use opnca_policy::{
    BlqPolicy, BlqSubstitution, MissingnessPolicy, RoutePolicy, TerminalSelectionPolicy,
};
use opnca_reference_engine::{ReferenceEngine, ReferenceTerminalMode};
use opnca_tensor_engine::TensorEngine;
use opnca_types::{
    AxisLayout, BatchInput, BatchMetadata, MetricId, ProfileId, Route, UnitSpecification,
};
use opnca_validation::strategies::{arbitrary_batch, arbitrary_batch_with_route};
use proptest::strategy::{Strategy, ValueTree};
use proptest::test_runner::{Config, TestRng, TestRunner};
use serde::{Deserialize, Serialize};

use crate::error::IoError;
use crate::gather::{gather_reference, gather_tensor};
use crate::input::{
    BlqSection, IntegrationSection, MissingnessSection, RouteSection, TerminalSection,
};
use crate::metric_id;

/// Relative-or-absolute agreement (see `opnca-validation/tests/terminal_vs_reference.rs`'s
/// `close_enough` — same idiom, reimplemented here since that helper is private to a
/// `tests/` binary and not part of any crate's public API).
pub fn close_enough(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1.0)
}

#[derive(Debug, Clone, Serialize)]
pub struct Disagreement {
    pub profile: usize,
    pub metric: String,
    pub tensor: Option<f64>,
    pub reference: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct CaseReport {
    pub description: String,
    pub agree: bool,
    pub disagreements: Vec<Disagreement>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AgreementReport {
    pub schema_version: &'static str,
    pub cases: Vec<CaseReport>,
}

impl AgreementReport {
    pub fn all_agree(&self) -> bool {
        self.cases.iter().all(|c| c.agree)
    }
}

const ALL_SCALAR_METRICS: &[MetricId] = &[
    MetricId::Cmax,
    MetricId::Tmax,
    MetricId::Cmin,
    MetricId::Tmin,
    MetricId::Clast,
    MetricId::Tlast,
    MetricId::AucLast,
    MetricId::AumcLast,
    MetricId::LambdaZ,
    MetricId::HalfLife,
    MetricId::AucInfObs,
    MetricId::AucInfPred,
    MetricId::PctAucExtrapolated,
    MetricId::AumcInfObs,
    MetricId::AumcInfPred,
    MetricId::TerminalSpan,
    MetricId::NumberTerminalHalfLives,
    MetricId::Cl,
    MetricId::Vz,
    MetricId::ClOverF,
    MetricId::VzOverF,
    MetricId::MrtInf,
    MetricId::Vss,
    MetricId::MrtSystem,
    MetricId::CmaxDoseNormalized,
    MetricId::AucLastDoseNormalized,
];

fn conventional_blq_policy() -> BlqPolicy {
    BlqPolicy {
        predose: BlqSubstitution::Zero,
        postdose: BlqSubstitution::Exclude,
        terminal: BlqSubstitution::Exclude,
    }
}

fn compare(
    profile: usize,
    tensor_row: &[opnca_types::MetricResult],
    reference_row: &[opnca_types::MetricResult],
    tol: f64,
    out: &mut Vec<Disagreement>,
) {
    for (t, r) in tensor_row.iter().zip(reference_row.iter()) {
        let agree = match (t.value, r.value) {
            (Some(a), Some(b)) => close_enough(a, b, tol),
            (None, None) => true,
            _ => false,
        };
        if !agree {
            out.push(Disagreement {
                profile,
                metric: metric_id::token(t.metric).to_string(),
                tensor: t.value,
                reference: r.value,
            });
        }
    }
}

/// Run one generated batch through both engines and report disagreements.
fn run_case(
    description: String,
    batch: &BatchInput,
    integration: &opnca_policy::IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
) -> CaseReport {
    let tensor_engine = TensorEngine::new(NdarrayBackend);
    let reference_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let blq = conventional_blq_policy();

    let tensor_results = gather_tensor(
        &tensor_engine,
        batch,
        ALL_SCALAR_METRICS,
        integration,
        terminal,
        route,
        &blq,
        MissingnessPolicy::ExcludeAndBridge,
    );
    let reference_results = gather_reference(
        &reference_engine,
        batch,
        ALL_SCALAR_METRICS,
        integration,
        terminal,
        route,
        &blq,
        MissingnessPolicy::ExcludeAndBridge,
        "reference:rolling",
    );

    let mut disagreements = Vec::new();
    match (tensor_results, reference_results) {
        (Ok(t), Ok(r)) => {
            for (i, (trow, rrow)) in t.iter().zip(r.iter()).enumerate() {
                compare(i, trow, rrow, 1e-6, &mut disagreements);
            }
        }
        (Err(e), _) | (_, Err(e)) => disagreements.push(Disagreement {
            profile: 0,
            metric: format!("<gather error: {e}>"),
            tensor: None,
            reference: None,
        }),
    }

    CaseReport {
        agree: disagreements.is_empty(),
        description,
        disagreements,
    }
}

fn draw<S: Strategy>(strategy: S, seed: [u8; 32]) -> S::Value {
    let mut runner = TestRunner::new_with_rng(
        Config::default(),
        TestRng::from_seed(proptest::test_runner::RngAlgorithm::ChaCha, &seed),
    );
    strategy
        .new_tree(&mut runner)
        .expect("strategy generation should not fail")
        .current()
}

/// A fixed-seed built-in battery (spec §14.1 Layer 2) — deterministic across runs so
/// `opnca validate` without `--fixtures` is reproducible, not a fresh random draw
/// every invocation.
pub fn run_builtin_battery(
    integration: &opnca_policy::IntegrationPolicy,
    terminal: &TerminalSelectionPolicy,
    route: &RoutePolicy,
) -> AgreementReport {
    let seed = [7u8; 32];
    let sizes: &[(usize, usize)] = &[(1, 6), (4, 12), (16, 24)];
    let routes = [
        Route::Extravascular,
        Route::IntravenousBolus,
        Route::IntravenousInfusion,
    ];

    let mut cases = Vec::new();
    for &(n_profiles, n_time) in sizes {
        let batch = draw(arbitrary_batch(n_profiles, n_time), seed);
        cases.push(run_case(
            format!("arbitrary_batch(n_profiles={n_profiles}, n_time={n_time})"),
            &batch,
            integration,
            terminal,
            route,
        ));
        for r in routes {
            let batch = draw(arbitrary_batch_with_route(n_profiles, n_time, r), seed);
            cases.push(run_case(
                format!(
                    "arbitrary_batch_with_route(n_profiles={n_profiles}, n_time={n_time}, route={r:?})"
                ),
                &batch,
                integration,
                terminal,
                route,
            ));
        }
    }

    AgreementReport {
        schema_version: "opnca-validation-report/v1",
        cases,
    }
}

// ---- JSON fixtures (Layer 1: exact closed-form fixtures) ----

#[derive(Debug, Clone, Deserialize)]
pub struct Fixture {
    pub schema_version: u32,
    pub description: String,
    pub integration: IntegrationSection,
    pub terminal: TerminalSection,
    #[serde(default)]
    pub route: Option<RouteSection>,
    #[serde(default)]
    pub blq: Option<BlqSection>,
    #[serde(default)]
    pub missingness: Option<MissingnessSection>,
    pub profiles: Vec<FixtureProfile>,
    #[serde(default = "default_tolerance")]
    pub tolerance: f64,
}
fn default_tolerance() -> f64 {
    1e-6
}

#[derive(Debug, Clone, Deserialize)]
pub struct FixtureProfile {
    pub id: String,
    pub dose: f64,
    pub route: String,
    pub times: Vec<f64>,
    pub concentrations: Vec<f64>,
    #[serde(default)]
    pub blq: Vec<bool>,
    #[serde(default)]
    pub missing: Vec<bool>,
    #[serde(default)]
    pub excluded: Vec<bool>,
    #[serde(default)]
    pub lloq: Option<Vec<f64>>,
    pub expected: std::collections::BTreeMap<String, f64>,
}

pub const FIXTURE_SCHEMA_VERSION: u32 = 1;

fn parse_route(raw: &str) -> Route {
    match raw {
        "iv-bolus" => Route::IntravenousBolus,
        "iv-infusion" => Route::IntravenousInfusion,
        _ => Route::Extravascular,
    }
}

fn fixture_batch(fixture: &Fixture) -> BatchInput {
    let n_profiles = fixture.profiles.len();
    let n_time = fixture
        .profiles
        .iter()
        .map(|p| p.times.len())
        .max()
        .unwrap_or(0);
    let mut actual_time = Array2::<f64>::zeros((n_profiles, n_time));
    let mut concentration = Array2::<f64>::zeros((n_profiles, n_time));
    let mut structural = Array2::<bool>::from_elem((n_profiles, n_time), true);
    let mut observed = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut blq = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut missing = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let mut excluded = Array2::<bool>::from_elem((n_profiles, n_time), false);
    let has_lloq = fixture.profiles.iter().any(|p| p.lloq.is_some());
    let mut lloq = has_lloq.then(|| Array2::<f64>::zeros((n_profiles, n_time)));
    let mut dose = Array2::<f64>::zeros((n_profiles, 1));
    let mut route = Vec::with_capacity(n_profiles);
    let mut profile_ids = Vec::with_capacity(n_profiles);

    for (i, p) in fixture.profiles.iter().enumerate() {
        profile_ids.push(ProfileId(p.id.clone()));
        dose[[i, 0]] = p.dose;
        route.push(parse_route(&p.route));
        for (t, (&time, &conc)) in p.times.iter().zip(p.concentrations.iter()).enumerate() {
            actual_time[[i, t]] = time;
            concentration[[i, t]] = conc;
            structural[[i, t]] = false;
            blq[[i, t]] = p.blq.get(t).copied().unwrap_or(false);
            missing[[i, t]] = p.missing.get(t).copied().unwrap_or(false);
            excluded[[i, t]] = p.excluded.get(t).copied().unwrap_or(false);
            observed[[i, t]] = !blq[[i, t]] && !missing[[i, t]];
            if let (Some(values), Some(tensor)) = (&p.lloq, lloq.as_mut()) {
                tensor[[i, t]] = values[t];
            }
        }
    }

    BatchInput {
        concentration,
        actual_time,
        nominal_time: None,
        structural,
        observed,
        blq,
        missing,
        excluded,
        lloq,
        layout: AxisLayout::DenseRectangular,
        metadata: BatchMetadata {
            profile_ids,
            dose,
            route,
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
    }
}

pub fn load_fixture(path: &Path) -> Result<Fixture, IoError> {
    let raw = std::fs::read_to_string(path).map_err(|source| IoError::Read {
        path: path.display().to_string(),
        source,
    })?;
    let fixture: Fixture = serde_json::from_str(&raw)?;
    if fixture.schema_version != FIXTURE_SCHEMA_VERSION {
        return Err(IoError::UnsupportedSchemaVersion {
            found: fixture.schema_version,
            expected: FIXTURE_SCHEMA_VERSION,
        });
    }
    Ok(fixture)
}

/// Run one fixture against both engines, checking each profile's `expected` map.
pub fn run_fixture(fixture: &Fixture) -> Result<CaseReport, IoError> {
    let batch = fixture_batch(fixture);
    let integration = fixture.integration.to_policy()?;
    let terminal = fixture.terminal.to_policy()?;
    let route = fixture
        .route
        .as_ref()
        .map(RouteSection::to_policy)
        .unwrap_or(RoutePolicy {
            require_identifiable_systemic_volume: true,
        });
    let blq = fixture
        .blq
        .as_ref()
        .map(BlqSection::to_policy)
        .transpose()?
        .unwrap_or_else(conventional_blq_policy);
    let missingness = fixture
        .missingness
        .as_ref()
        .map(MissingnessSection::to_policy)
        .transpose()?
        .unwrap_or(MissingnessPolicy::ExcludeAndBridge);

    // Union of every profile's expected keys, so a multi-profile fixture can pin
    // route-gated metrics (cl / vz / vss) on only the profiles where they're
    // identifiable without those metrics silently going unrequested.
    let mut metrics: Vec<MetricId> = Vec::new();
    for profile in &fixture.profiles {
        for key in profile.expected.keys() {
            if let Some(metric) = metric_id::parse(key) {
                if !metrics.contains(&metric) {
                    metrics.push(metric);
                }
            }
        }
    }

    let tensor_engine = TensorEngine::new(NdarrayBackend);
    let reference_engine = ReferenceEngine::new(ReferenceTerminalMode::RollingSufficientStatistics);
    let tensor_results = gather_tensor(
        &tensor_engine,
        &batch,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
    )
    .map_err(|e| IoError::InvalidValue {
        column: "fixture".into(),
        row: 0,
        value: fixture.description.clone(),
        reason: e.to_string(),
    })?;
    let reference_results = gather_reference(
        &reference_engine,
        &batch,
        &metrics,
        &integration,
        &terminal,
        &route,
        &blq,
        missingness,
        "reference:rolling",
    )
    .map_err(|e| IoError::InvalidValue {
        column: "fixture".into(),
        row: 0,
        value: fixture.description.clone(),
        reason: e.to_string(),
    })?;

    let mut disagreements = Vec::new();
    for (i, profile) in fixture.profiles.iter().enumerate() {
        for (metric_name, &expected) in &profile.expected {
            let Some(metric) = metric_id::parse(metric_name) else {
                continue;
            };
            let tensor_value = tensor_results[i]
                .iter()
                .find(|r| r.metric == metric)
                .and_then(|r| r.value);
            let reference_value = reference_results[i]
                .iter()
                .find(|r| r.metric == metric)
                .and_then(|r| r.value);
            let tensor_agrees = tensor_value
                .map(|a| close_enough(a, expected, fixture.tolerance))
                .unwrap_or(false);
            let reference_agrees = reference_value
                .map(|a| close_enough(a, expected, fixture.tolerance))
                .unwrap_or(false);
            if !tensor_agrees || !reference_agrees {
                disagreements.push(Disagreement {
                    profile: i,
                    metric: format!(
                        "{metric_name} (expected {expected}, tensor_ok={tensor_agrees}, reference_ok={reference_agrees})"
                    ),
                    tensor: tensor_value,
                    reference: reference_value,
                });
            }
        }
    }

    Ok(CaseReport {
        description: fixture.description.clone(),
        agree: disagreements.is_empty(),
        disagreements,
    })
}

pub fn run_fixture_dir(dir: &Path) -> Result<AgreementReport, IoError> {
    let mut cases = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .map_err(|source| IoError::Read {
            path: dir.display().to_string(),
            source,
        })?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("json"))
        .collect();
    entries.sort();
    for path in entries {
        let fixture = load_fixture(&path)?;
        cases.push(run_fixture(&fixture)?);
    }
    Ok(AgreementReport {
        schema_version: "opnca-validation-report/v1",
        cases,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixtures_dir() -> std::path::PathBuf {
        // crates/opnca-io -> repo root -> validation/analytical
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("validation/analytical")
    }

    fn pknca_fixtures_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .join("validation/pknca-fixtures")
    }

    #[test]
    fn analytical_fixtures_pass() {
        let report = run_fixture_dir(&fixtures_dir()).unwrap();
        for case in &report.cases {
            assert!(
                case.agree,
                "fixture {:?} disagreed: {:?}",
                case.description, case.disagreements
            );
        }
        assert!(report.cases.len() >= 3, "expected at least 3 fixtures");
    }

    #[test]
    fn pknca_comparator_fixtures_pass() {
        let report = run_fixture_dir(&pknca_fixtures_dir()).unwrap();
        assert!(
            !report.cases.is_empty(),
            "expected a PKNCA comparator fixture"
        );
        for case in &report.cases {
            assert!(
                case.agree,
                "PKNCA fixture {:?} disagreed: {:?}",
                case.description, case.disagreements
            );
        }
    }

    #[test]
    fn builtin_battery_agrees() {
        let integration = opnca_policy::IntegrationPolicy {
            method: opnca_policy::IntegrationMethod::LinearUpLogDown,
            bridge_missing: true,
            actual_time_required: true,
            aumc_linear_rule: opnca_policy::AumcLinearRule::default(),
            iv_bolus_c0: opnca_policy::IvBolusC0Policy::default(),
        };
        let terminal = TerminalSelectionPolicy {
            min_points: 3,
            adjusted_r2_tolerance: 1e-4,
            exclude_tmax: true,
            require_positive_lambda: true,
            min_adjusted_r2: None,
            min_half_life_span: None,
            max_auc_extrapolated_pct: None,
            estimator: opnca_policy::TerminalEstimator::Ols,
            compatibility: opnca_policy::CompatibilityMode::Pknca,
        };
        let route = RoutePolicy {
            require_identifiable_systemic_volume: true,
        };
        let report = run_builtin_battery(&integration, &terminal, &route);
        assert!(!report.cases.is_empty());
        for case in &report.cases {
            assert!(
                case.agree,
                "case {:?} disagreed: {:?}",
                case.description, case.disagreements
            );
        }
    }
}
