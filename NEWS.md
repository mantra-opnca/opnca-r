# opnca

# opnca (development version)

## New features

* Add `check_data_format()`/`suggest_opnca_args()` to detect whether input
  data follows ADaM PC/EX, NONMEM-style, or opnca-native column conventions
  and report matches, gaps, and unit labels found (no automatic
  transformation or unit conversion). Closes #2.
* Add `opnca_app()`, a local `plumber2` + vanilla-JS/HTML app for browsing
  loaded-dataset concentration-time profiles, generating `opnca()` call
  code (including the full terminal-phase/`lambda_z` selection rule set,
  not just Tmax exclusion) with a live results preview, and visualizing
  cohort morphometry and FIM compartmental-analysis results. Closes #3.

## Documentation

* Add a data-format-conventions vignette
  (`vignette("a08-data-format-conventions")`).
* Add an interactive-app vignette (`vignette("a09-interactive-app")`).

# opnca 0.1.0

## New features

* Batch-level R bindings (via extendr) to the opnca Rust tensor-native
  pharmacokinetic NCA engine: `opnca()`, `diagnostics()`,
  `terminal_candidates()`, `terminal_rules()`.
* Bioequivalence and outlier/missingness tooling: `opnca_bioequivalence()`,
  `screen_outliers()`, `point_outlier_rules()`, `blq_model()`,
  `imputation_model()`.
* Cohort morphometry: `opnca_morphometry()`.
* Optimal sampling design: `opnca_sampling_design()`.
* Regulatory research modules: `opnca_cqt()`, `opnca_dose_proportionality()`,
  `opnca_metabolite()`, `opnca_fim()`.
* Validation and benchmarking against the reference engine:
  `validate_engines()`, `benchmark_opnca()`.

## Documentation

* Add a pkgdown site, a categorized roxygen2 reference index, and per-module
  vignettes covering core NCA, bioequivalence/outliers/BLQ, cohort
  morphometry, optimal sampling design, the regulatory research modules, and
  validation/benchmarking. Closes #1.
* Fix the README's R-package documentation link, which only resolved inside
  a parent-monorepo checkout and 404'd for a standalone clone of this repo.

## Infrastructure

* Add CI (`R-CMD-check`, `test-coverage`), a `pkgdown` build/deploy workflow,
  and `VERSION`-file-driven release automation.
* Align `DESCRIPTION`, `.Rbuildignore`, and `.gitignore` with this package's
  sibling R packages (author metadata, `URL`/`BugReports`,
  `Config/testthat/edition`, standard R-project ignores) and add a `LICENSE`
  file (Apache License 2.0, matching the existing `DESCRIPTION` field).
