# opnca-ml

`opnca-ml` contains experimental pharmacokinetic modeling and clinical-pharmacology
research built around the core `opnca` types and tensor engine. It is outside the
production NCA engine dependency graph and has no default features.

The crate is not an NLME population-modeling system, and its reconstruction,
morphometry, information-geometry, C-QTc, dose-proportionality, and
metabolite/unbound modules should not be treated as validated production NCA merely
because they share repository infrastructure.

## Modules

| Area | Main modules | Purpose |
|---|---|---|
| Differentiable NCA | `differentiable`, `design`, `optimization`, `simulation` | Analytical sensitivities, sampling-design optimization, and simulation-resident workflows. |
| Reconstruction | `clean_curve`, `reconstruction`, `empirical_ode_model`, `pk_ode_model` | Model-assisted concentration-curve reconstruction and latent adaptation. |
| Cohort geometry | `geometry`, `morphometry` | Information metrics, structural screening, initial estimates, and cohort trajectory analysis. |
| C-QTc | `cqt` | Concentration-QTc models, prediction, diagnostics, and calibration simulations. |
| Dose proportionality | `dose_proportionality` | Power models, decision intervals, local elasticity, and lack-of-fit checks. |
| Metabolite and unbound PK | `metabolite` | Exposure ratios, MIST screening, kinetic diagnostics, and free-fraction propagation. |
| Data and evaluation | `data`, `endpoints`, `evaluation`, `readout` | Dataset preparation, endpoints, metrics, and reports. |

## Features

The default build includes the analytical and simulation contracts without a neural
backend:

```bash
cargo test -p opnca-ml
```

Optional features are explicit:

| Feature | Adds |
|---|---|
| `burn-flex` | Burn inference, SafeTensors support, and latent adaptation. |
| `training` | Burn autodiff and training examples. |
| `flex-rayon` | Rayon support for the optional Flex backend. |
| `flex-nca-experiments` | Experimental Flex NCA kernels. |

Examples that require a feature declare it in `Cargo.toml`. For example:

```bash
cargo run -p opnca-ml --example train_synthetic --features training --release
cargo run -p opnca-ml --example evaluate_theoph --features burn-flex --release
```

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
```

The command-line and R surfaces for selected research modules are documented in the
[user guide](../../docs/guide/15_regulatory_research_modules.md). Availability at an
interface does not change the modules' experimental status.
