# opnca for R

<!-- badges: start -->
[![R-CMD-check](https://github.com/jprybylski/opnca-r/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/jprybylski/opnca-r/actions/workflows/R-CMD-check.yaml)
[![Codecov test coverage](https://codecov.io/gh/jprybylski/opnca-r/branch/main/graph/badge.svg)](https://codecov.io/gh/jprybylski/opnca-r)
<!-- badges: end -->

This directory contains the `opnca` R package, implemented with `extendr` over the
same batch-level Rust core used by the command-line interface.

Each exported analysis entry point sends a complete dataset to Rust in one call.
Vectors are copied into a Rust `BatchInput`; the package does not claim zero-copy R
matrix interoperability. The R interface does not reimplement the scientific
calculations.

Full documentation, including a getting-started guide and a vignette for every
module, lives at **<https://jprybylski.github.io/opnca-r/>**.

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
| `opnca_bioequivalence()` | Built-in or custom-design bioequivalence and rBA summaries. |
| `screen_outliers()` | Point, trajectory, metric, crossover-delta, and leverage diagnostics. |
| `diagnostics()` | Selected suffix, model-fit, optimizer, and imputation diagnostics. |
| `validate_engines()` | Tensor/reference differential validation. |

See the [full reference index](https://jprybylski.github.io/opnca-r/reference/) and
[vignettes](https://jprybylski.github.io/opnca-r/articles/) for every exported
function, including cohort morphometry, optimal sampling design, and the
experimental C-QTc/dose-proportionality/metabolite research modules (these should
not be conflated with the production NCA engine — see their vignette for current
arguments and limitations).

## Package layout

- `R/` contains the user-facing R functions and S3 methods.
- `man/` and `NAMESPACE` are generated from roxygen documentation.
- `vignettes/` contains one article per module, built into the pkgdown site above.
- `src/rust/` is a self-contained Rust workspace used when building the source package,
  kept current via the parent `opnca` monorepo's `scripts/sync_r_crates.sh`.
- `src/entrypoint.c`, `src/Makevars*`, `configure*`, and `cleanup*` are generated build
  glue.

Generated files should be refreshed with the package's `rextendr`/`roxygen2` workflow
rather than edited by hand. Argument names intentionally follow the CLI vocabulary so
the two interfaces describe the same policies and outputs.
