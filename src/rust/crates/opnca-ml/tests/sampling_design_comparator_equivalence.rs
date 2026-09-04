//! Differential test (issue #36): checks that opnca's Adam-based analytical-gradient
//! sampling-design optimizer reaches a comparably low loss to an independent
//! `scipy.optimize.minimize` (L-BFGS-B) solve of the *same explicit* closed-form
//! AUC-only + spacing-penalty objective, on a fixed scenario.
//!
//! This is a convergence-quality cross-check against an independent general-purpose
//! optimizer, not a comparison against a named optimal-sampling-design package (PFIM,
//! PopED) -- see `validation/comparators/sampling_design/README.md` for that
//! distinction. Fixture provenance:
//! `validation/comparators/sampling_design/generate_sampling_design_comparator.py`.

use std::fs;

use opnca_ml::{optimize_sampling_design_gradient, DesignOptimizationConfig, OneCompParameters};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct ComparatorScenario {
    dose: f64,
    clearance: f64,
    volume: f64,
    ka: f64,
    bioavailability: f64,
    true_auc: f64,
}

#[derive(Debug, Deserialize)]
struct ComparatorConfig {
    min_time: f64,
    max_time: f64,
    spacing_penalty_weight: f64,
}

#[derive(Debug, Deserialize)]
struct ComparatorFixture {
    scenario: ComparatorScenario,
    config: ComparatorConfig,
    initial_times: Vec<f64>,
    final_loss: f64,
}

#[test]
fn analytical_gradient_optimizer_reaches_comparable_loss_to_independent_scipy_solve() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../validation/comparators/sampling_design/sampling_design_comparator.json"
    );
    let raw = fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("failed to read comparator fixture at {path}: {e}"));
    let fixture: ComparatorFixture =
        serde_json::from_str(&raw).expect("comparator fixture should be valid JSON");

    let params = OneCompParameters {
        dose: fixture.scenario.dose,
        clearance: fixture.scenario.clearance,
        volume: fixture.scenario.volume,
        ka: Some(fixture.scenario.ka),
        bioavailability: fixture.scenario.bioavailability,
    };

    // A generous iteration budget (independent of the small 40-iteration setting the
    // plain unit test uses, which only checks that loss decreases, not full
    // convergence) so this is a genuine "did opnca's optimizer reach a comparably
    // good optimum" check, not an artifact of an under-run budget.
    let config = DesignOptimizationConfig {
        max_iterations: 500,
        learning_rate: 0.1,
        min_time: fixture.config.min_time,
        max_time: fixture.config.max_time,
        min_spacing: 0.25,
        spacing_penalty_weight: fixture.config.spacing_penalty_weight,
        ..DesignOptimizationConfig::default()
    };

    let result = optimize_sampling_design_gradient(
        &fixture.initial_times,
        fixture.scenario.true_auc,
        &params,
        &config,
    )
    .unwrap();

    // Tolerance justified a priori: this is a simple, low-dimensional (3 free
    // interior points), well-conditioned, near-convex-near-optimum problem, so both
    // a properly-run analytical-gradient Adam optimizer and a general-purpose
    // quasi-Newton solver (scipy's L-BFGS-B) are expected to reach within a small
    // constant factor of the same near-global optimum -- not necessarily an
    // identical value, since the two optimizers use different algorithms,
    // parameterizations (Adam's moment estimates vs. L-BFGS-B's Hessian
    // approximation), and stopping rules.
    let ratio = result.final_loss / fixture.final_loss;
    assert!(
        ratio < 3.0,
        "opnca final_loss={} should be within 3x of the independent scipy final_loss={} \
         (ratio={ratio}); optimal_times={:?}",
        result.final_loss,
        fixture.final_loss,
        result.optimal_times
    );
    assert!(
        result.final_loss < fixture.final_loss * 3.0 + 1e-6,
        "sanity check on the same bound with an additive floor for near-zero losses"
    );
}
