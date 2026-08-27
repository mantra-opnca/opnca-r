# bindings/r/

The R package `opnca`, built as an `extendr` bridge to the Rust core (Phase 6-9,
issues #7/#8/#9/#10, `docs/opnca_tensor_native_specification.md` §15).

Non-negotiables this build satisfies (spec §11.8, §13.6):

- Every exported R entry point (`opnca()`, `opnca_bioequivalence()`, `screen_outliers()`,
  `validate_engines()`, `terminal_candidates()`, `benchmark_opnca()`) makes **one batch-level Rust call** per dataset. No R-side
  `lapply()` over subjects — the six `#[extendr]` functions in
  `src/rust/src/lib.rs` (`rust_calculate`, `rust_bioequivalence`, `rust_screen_outliers`,
  `rust_validate_engines`, `rust_terminal_candidates`, `rust_benchmark_opnca`) each take R vectors directly and
  call `opnca_io::input::batch_from_columns` once, reusing the exact same functions
  `opnca-cli` calls — not a separate, potentially-diverging implementation.
- No claim of zero-copy `ndarray`/R-matrix interop — this binding passes R vectors
  across the FFI boundary and builds a fresh `BatchInput` on the Rust side (the same
  `batch_from_columns` path the CLI's CSV reader uses), not a zero-copy matrix cast.
- Layout/conversion cost is not folded into any claimed "Rust core" timing —
  `benchmark_opnca()` reuses `opnca-cli`'s own `Instant`-based three-condition
  harness logic, which times the same Rust-side work the CLI benchmark command times.

## Structure

- `DESCRIPTION`/`NAMESPACE`/`man/` — standard R package metadata, `roxygen2`-generated.
- `R/opnca.R` — `opnca()` (returns an S3 `opnca_fit`), `opnca_bioequivalence()` (returns an S3 `opnca_be`),
  `screen_outliers()` (returns an S3 `opnca_outliers`), `point_outlier_rules()`, `as.data.frame()`,
  `print()`, `diagnostics()`, `terminal_candidates()`, `terminal_rules()`
  (mirrors spec §13.6's `terminal_rules(min_points=3L, adjusted_r2_tolerance=1e-4,
  exclude_tmax=TRUE)` shape), `validate_engines()`, `benchmark_opnca()`. Argument
  names mirror `opnca-cli`'s own flag vocabulary (`terminal_min_points`,
  `terminal_exclude_tmax`, `reference_terminal`, etc.) so the CLI and R interfaces
  read as the same product, per spec §13.1.
  Bioequivalence evaluation supports 2x2, 2x4 (with RSABE), parallel, and Williams designs,
  joint bivariate TOST, wild bootstrap-t, and decision leverage derivatives. Outlier screening
  evaluates multi-tiered observation rules, trajectory Mahalanobis distances, scalar metric outliers,
  and leave-one-timepoint-out (LOTO) leverage.
  Phase 7 added optional nominal-time, LLOQ, BLQ, missing, and excluded columns plus
  deterministic predose/postdose/terminal BLQ and bridge/no-bridge arguments. Result
  data frames include the per-profile state and gap provenance counts. Phase 8 adds
  `blq_model("censored_lognormal")`, which appends model-assisted terminal rows while
  retaining observed-only rows by default; `diagnostics()` exposes the selected
  suffix, criterion, likelihood, sigma, convergence, boundary, separation, and
  quantifiable-information fields. Phase 9 adds `imputation_model()`, one row per
  retained sensitivity scenario, and seed/replicate/tile/modified-cell/dispersion
  provenance.
- `R/extendr-wrappers.R` — `rextendr`-generated, do not hand-edit.
- `src/rust/` — its own Cargo workspace root (**not** an `opnca` workspace member;
  path-dependencies on `../../../../crates/opnca-io`, `opnca-tensor-engine`,
  `opnca-reference-engine`, `opnca-backend-ndarray`, `opnca-policy`, `opnca-types`).
  `src/rust/src/lib.rs` holds the four `#[extendr]` entry points.
- `src/entrypoint.c`, `src/Makevars.in`, `src/Makevars.win.in`, `configure`,
  `configure.win`, `cleanup`, `cleanup.win` — `rextendr`-generated build glue.

## Building and testing locally

```r
devtools::load_all("bindings/r")
# or: R CMD INSTALL bindings/r
# Run test suite:
devtools::test("bindings/r")
```

Verified this way against `opnca-cli calculate` on identical input: results are
bit-identical for both `engine = "tensor"` and `engine = "reference"`.
`validate_engines()`, `terminal_candidates()` (cross-checked against `opnca explain`),
and `benchmark_opnca()` were exercised the same way.

Phase 7 was additionally verified end-to-end against the pinned PKNCA 0.12.1
conventional BLQ/missingness fixture: R returned the same 26.64042561333445 AUC and
the expected `blq_substituted`/`missing_segment_bridged` flags.

Phase 8 was verified end-to-end on `validation/censoring/terminal_blq.csv`: one R
batch call returned distinct `observed_only` and `model_assisted` rows for lambda-z,
half-life, and AUC-infinity. Every assisted row carried
`model_assisted_estimate;blq_censored_likelihood`, a converged optimizer state, and
the same fitted values as `opnca calculate --blq-policy censored-lognormal`.

Phase 9 is executable on `validation/imputation/occasion_missing.csv`. Use
`missingness = "multiple-imputation"`, supply `nominal_time`, and pass
`imputation_model("occasion_lognormal", sensitivity_shifts = c(-0.5, 0, 0.5))`.
One dataset still crosses the FFI boundary once; Rust expands each replicate tile as a
whole batch, runs the same tensor graph as CLI, and returns pooled rows whose
within-imputation and total variances remain `NA` when only between-imputation
dispersion is defensible.

## Clinical Trial Simulations & Metadata Retention

In large clinical trial simulations where profiles have multi-column keys (`SIM_ID`, `TREATMENT_ARM`, `USUBJID`) and demographic covariates:
1. Create a composite key column: `sim_data$profile_id <- paste(sim_data$SIM_ID, sim_data$USUBJID, sep = "_")`
2. Extract distinct profile-level metadata: `profile_meta <- distinct(sim_data, profile_id, SIM_ID, USUBJID, ARM, AGE, WEIGHT, DOSE)`
3. Run `fit <- opnca(sim_data, id = "profile_id", ...)` in one whole-batch call.
4. Pivot wide: `nca_wide <- as.data.frame(fit) %>% select(profile_id, metric, value) %>% tidyr::pivot_wider(names_from = metric, values_from = value)`
5. Join back: `sim_profiles_with_nca <- left_join(profile_meta, nca_wide, by = "profile_id")`

## Known limitation

This only installs correctly **in place**, from inside the monorepo checkout
(`R CMD INSTALL bindings/r` or `devtools::load_all("bindings/r")`) — a portable
`R CMD build` tarball would fail to reinstall elsewhere because `src/rust`'s path
dependencies (`../../../../crates/opnca-*`) don't resolve outside this repo tree.
Vendoring the Rust sources into `src/rust/vendor/` would fix this for real
CRAN-style redistribution, but that's out of scope for Phase 6-9 — local monorepo
development is the only use case so far. `DESCRIPTION`'s `License:` field is also
still `usethis`'s placeholder text, since the repo has no `LICENSE` file or license
decision to draw from; pick a real value before any CRAN-style packaging is attempted.
