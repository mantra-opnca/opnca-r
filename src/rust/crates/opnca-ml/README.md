# opnca-ml

`opnca-ml` contains model-assisted pharmacokinetic modeling and clinical-pharmacology
extensions built around the core `opnca` types and tensor engine, used unconditionally
by `opnca-cli` (C-QTc, dose-proportionality, metabolite/unbound, cohort morphometry,
information geometry, differentiable NCA). It has **no optional features and no
dependency on `burn`/`burn-flex`** — a plain `cargo build -p opnca-ml`/`cargo test -p
opnca-ml` exercises the whole crate.

The Burn/Flex-based neural-reconstruction and tensor-backend research this crate used
to contain (a latent attentive neural process, mechanistic/empirical neural-ODE
reconstructors, and the Flex-vs-ndarray benchmark harness) now lives in the sibling
[`opnca-ml-research`](../opnca-ml-research/README.md) crate, split out so the default
build/test/CI graph never needs `burn` at all. See that crate's README for why it's
kept separate rather than deleted (issues #18/#19: documented negative results).

The crate is not an NLME population-modeling system, and its reconstruction,
morphometry, information-geometry, C-QTc, dose-proportionality, and
metabolite/unbound modules should not be treated as validated to the same standard as
the core tensor/reference NCA engines merely because they share repository
infrastructure.

## Modules

| Area | Main modules | Purpose |
|---|---|---|
| Differentiable NCA | `differentiable`, `design`, `optimization`, `simulation` | Analytical sensitivities, prior-driven multi-metric-weighted sampling-design proposal (`optimization::design::propose_sampling_design`, issue #36), and simulation-resident workflows. |
| Reconstruction | `clean_curve`, `reconstruction` | The `ProfileReconstructor` trait and non-neural reconstruction helpers; neural implementations live in `opnca-ml-research`. |
| Cohort geometry | `geometry`, `morphometry` | Information metrics, structural screening, initial estimates, and cohort trajectory analysis. |
| C-QTc | `cqt` | Concentration-QTc models, prediction, diagnostics, and calibration simulations. |
| Dose proportionality | `dose_proportionality` | Power models, decision intervals, local elasticity, and lack-of-fit checks. |
| Metabolite and unbound PK | `metabolite` | Exposure ratios, MIST screening, kinetic diagnostics, and free-fraction propagation. |
| Data and evaluation | `data`, `endpoints`, `evaluation`, `readout` | Dataset preparation, endpoints, metrics, and reports. |

## Evidence and limitations

Evidence is organized by the question being asked:

- [Fixed-input comparators](../../validation/comparators/) check implementation
  equivalence against independent R or Python calculations.
- [Calibration studies](../../validation/ml/) simulate from known truth and report
  bias, coverage, error rates, or selection behavior.
- [Illustrative research reports](../../validation/research/) exercise the real code
  on deterministic example datasets but are not repeated-sampling calibration.
- [Public dataset records](../../validation/ml/public_datasets/README.md) preserve
  source provenance, normalization, observed NCA comparisons, and reconstruction
  assessments.
- Rejected reconstruction approaches and negative results remain documented under
  `validation/ml/`; they are evidence about those experiments, not active APIs.

Several assessments have important limitations, including uneven morphometry interval
coverage, weak recovery for some reconstruction endpoints, and model-specific
calibration matrices. Read the report beside an artifact before citing its headline
number.

## Reproducing reports

Fixed-seed calibration examples generate both machine-readable JSON and their Markdown
summaries:

```bash
cargo run -p opnca-ml --example run_cqt_calibration --release
cargo run -p opnca-ml --example run_dose_proportionality_calibration --release
cargo run -p opnca-ml --example run_metabolite_calibration --release
cargo run -p opnca-ml --example run_fim_calibration --release
cargo run -p opnca-ml --example run_sampling_design_calibration --release
```

The command-line and R surfaces for selected research modules are documented in the
[user guide](../../docs/guide/15_regulatory_research_modules.md) and, for the
sampling-design proposal utility, [chapter 17](../../docs/guide/17_optimal_sampling_design.md).
Availability at an interface does not change the modules' experimental status.
