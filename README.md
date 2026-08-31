# opnca for R

This directory contains the `opnca` R package, implemented with `extendr` over the
same batch-level Rust core used by the command-line interface.

Each exported analysis entry point sends a complete dataset to Rust in one call.
Vectors are copied into a Rust `BatchInput`; the package does not claim zero-copy R
matrix interoperability. The R interface does not reimplement the scientific
calculations.

## Install and test

From the repository root:

```r
install.packages("bindings/r", repos = NULL, type = "source")
library(opnca)
```

For package development:

```r
devtools::load_all("bindings/r")
devtools::test("bindings/r")
```

Build a source package with vendored Cargo dependencies for offline or CRAN-style
checks:

```bash
bash bindings/r/tools/build_cran_package.sh
```

## Main interfaces

| Function | Purpose |
|---|---|
| `opnca()` | Batch NCA calculations with configurable terminal, BLQ, and missingness policies. |
| `diagnostics()` | Selected suffix, model-fit, optimizer, and imputation diagnostics. |
| `terminal_candidates()` | Candidate terminal windows and selection information. |
| `validate_engines()` | Tensor/reference differential validation. |
| `benchmark_opnca()` | The matched Rust benchmark harness exposed to R. |
| `opnca_bioequivalence()` | Built-in or custom-design bioequivalence and rBA summaries. |
| `screen_outliers()` | Point, trajectory, metric, crossover-delta, and leverage diagnostics. |
| `opnca_morphometry()` | Experimental cohort morphometry analysis. |

The package also exposes experimental C-QTc, dose-proportionality, and
metabolite/unbound workflows. These research modules should not be conflated with the
production NCA engine; see the [R guide](../../docs/guide/09_r_package.md) for current
arguments and limitations.

## Package layout

- `R/` contains the user-facing R functions and S3 methods.
- `man/` and `NAMESPACE` are generated from roxygen documentation.
- `src/rust/` is a self-contained Rust workspace used when building the source package.
- `src/entrypoint.c`, `src/Makevars*`, `configure*`, and `cleanup*` are generated build
  glue.

Generated files should be refreshed with the package's `rextendr`/`roxygen2` workflow
rather than edited by hand. Argument names intentionally follow the CLI vocabulary so
the two interfaces describe the same policies and outputs.
