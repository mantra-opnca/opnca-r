# opnca

<!-- badges: start -->
[![R-CMD-check](https://github.com/mantra-opnca/opnca-r/actions/workflows/R-CMD-check.yaml/badge.svg)](https://github.com/mantra-opnca/opnca-r/actions/workflows/R-CMD-check.yaml)
[![Codecov test coverage](https://codecov.io/gh/mantra-opnca/opnca-r/branch/main/graph/badge.svg)](https://app.codecov.io/gh/mantra-opnca/opnca-r)
<!-- badges: end -->

opnca is an R package for non-compartmental analysis (NCA) of
concentration-time data. It calculates exposure and terminal-phase parameters for
whole datasets at once, with explicit, configurable policies for terminal-phase
selection, below-quantification-limit (BLQ) values, missing observations and
excluded points. The numerical work is done by a compiled Rust engine, and the R
functions only prepare the data and shape the results.

It also includes bioequivalence summaries, outlier screening, cohort morphometry,
compartmental model comparison, sampling-design tools, and a point-and-click
web app (`opnca_app()`) for exploring a dataset without writing code.

> Research use only. opnca is a research tool. It has not been validated for
> clinical, diagnostic, or regulatory use. Its own validation covers a selection of
> synthetic cases, not any particular dataset or intended use, so it is your
> responsibility to verify that the results are accurate and suitable for your
> application before relying on them. The software is provided "as is", without
> warranty of any kind (see the licence). This applies equally to the command-line
> interface in the core [opnca](https://github.com/mantra-opnca/opnca) repository.

Documentation, a [getting-started guide](https://mantra-opnca.github.io/opnca-r/articles/a01-getting-started.html)
and an [article for every module](https://mantra-opnca.github.io/opnca-r/articles/) are at
<https://mantra-opnca.github.io/opnca-r/>.

## Installation

Each [release](https://github.com/mantra-opnca/opnca-r/releases) carries prebuilt binaries for macOS
(Apple silicon and Intel), Windows and Linux (x86-64 and arm64, glibc 2.39 or newer), which need no Rust
toolchain:

```r
install.packages("R6")
install.packages("opnca_<version>_R<minor>_macos-arm64.tgz", repos = NULL)
library(opnca)
```

Pick the file that matches your platform and R minor (`R.version$minor`), and check it against
`SHA256SUMS`. On Windows, first copy the zip to `opnca_<version>.zip`, since `install.packages()` reads the
package name from a Windows zip's file name; the article "Installing opnca" has this, the manifest, and the
renv cellar layout. For a machine without a binary, or without network access, the release also has
`opnca_<version>-vendored.tar.gz`: a source package that carries its Rust dependencies and installs offline
(`R CMD INSTALL opnca_<version>-vendored.tar.gz`; it still needs a Rust toolchain). From source, with network
access:

```r
# install.packages("remotes")
remotes::install_github("mantra-opnca/opnca-r")
```

Building from source needs a Rust toolchain (`cargo` and `rustc`, see <https://rustup.rs/>); on Windows
that means Rtools and the `x86_64-pc-windows-gnu` target. The
[installation article](https://mantra-opnca.github.io/opnca-r/articles/install.html) covers each route,
the supported R versions and platforms, and the checksum manifest.

## A first analysis

```r
library(opnca)

fit <- opnca(
  df,
  id = "USUBJID", time = "TIME", concentration = "CONC",
  dose = "DOSE", route = "ROUTE"
)
fit
```

All five columns are required. `route` must hold `iv-bolus`, `iv-infusion` or
`extravascular` for every profile (aliases such as `iv`, `infusion`, `po` and
`oral` also work); see the "Route" section of `?opnca`.

Arguments name the columns in your data. `suggest_opnca_args()` proposes arguments for your data, and `check_data_format()`
reports problems before you run anything. The
[getting-started article](https://mantra-opnca.github.io/opnca-r/articles/a01-getting-started.html)
walks through both.

## The web app

```r
opnca_app()
```

opens an interactive workspace in your browser: load a CSV (or a demo dataset),
map columns, inspect each profile, choose terminal-phase rules, review the
results and export tables, figures and a reproducible R script. Every analysis
step shows the equivalent R code. Outliers can be excluded by rule or by
clicking points, and the exclusions carry through to every analysis. The app
runs locally and needs no internet connection. See the
[app article](https://mantra-opnca.github.io/opnca-r/articles/app.html) for a
walk-through with screenshots.

## Main functions

| Function | Purpose |
|---|---|
| `opnca()` | Batch NCA with configurable terminal, BLQ, missing-value and exclusion policies. |
| `opnca_units()` | Declare the concentration, time and dose labels of a calculation (labels only; nothing is converted). |
| `opnca_tensors()` | The aligned concentration, time and observation-state tensors an analysis consumes, with NumPy and `.npz` export. |
| `opnca_bioequivalence()` | Built-in or custom-design bioequivalence and relative-bioavailability summaries. |
| `screen_outliers()` | Point, trajectory, metric, crossover-delta and leverage diagnostics. |
| `opnca_morphometry()` | Cohort-level shape summaries of concentration-time profiles. |
| `opnca_fim()` | Compartmental structure ranking and identifiability per subject or cohort. |
| `opnca_sampling_design()` | Optimal sampling design. |
| `diagnostics()` | Selected terminal suffix, model-fit, optimizer and imputation diagnostics. |
| `validate_engines()` | Differential validation of the two calculation engines. |
| `opnca_app()` | The interactive app. |

The [reference index](https://mantra-opnca.github.io/opnca-r/reference/) lists every
exported function. The C-QTc, dose-proportionality and metabolite functions are
experimental research modules and are not part of the production NCA engine; see
the [regulatory research modules article](https://mantra-opnca.github.io/opnca-r/articles/regulatory-research-modules.html)
for arguments and limitations.

## Getting help

Report bugs and request features at
<https://github.com/mantra-opnca/opnca-r/issues>.

## Development

```r
devtools::load_all(".")
devtools::test()
```

`man/` and `NAMESPACE` are generated by roxygen2; the `src/` build glue is
generated by rextendr. Regenerate them rather than editing by hand. The app's
browser tests live in `tests/e2e` (Playwright).

### Vendored Rust crates

`src/rust/` is synced from the upstream opnca monorepo. `src/rust/UPSTREAM`
records which upstream release (version and commit) it is, and every crate's
version must match it (this is separate from the R package version in
`VERSION`). After a re-sync, update `UPSTREAM` and run
`.github/scripts/check-crate-versions.sh --fix` (the monorepo's
`scripts/sync_r_crates.sh` does both). CI enforces the check; to also
run it before each local commit, use `git config core.hooksPath .githooks`.
