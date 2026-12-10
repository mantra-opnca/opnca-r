## Resubmission

This is a resubmission of a new package. The incoming pretest of 0.3.5 failed:

* On Windows the installation hung in `configure`. The configure script
  checked the vendored crate archive by running `tar -tJf` through `system2()`.
  On Windows that runs System32's `tar.exe`, and a build of it without xz
  support pipes the archive through an external `xz -d -qq`, which hung. In
  0.3.6 configure no longer runs `tar` or `xz`: it only reads the archive's xz
  header. The archive is unpacked by `Makevars.win` with Rtools' `tar`, as in
  other 'extendr' packages.
* On Debian the NOTE listed possibly misspelled words in DESCRIPTION. They are
  pharmacokinetic terms and the abbreviations NCA and BLQ, both spelled out in
  the Description. The package now has an `.aspell` dictionary with them.
* The NOTE also reported an invalid file URI (`app.html`) in the app vignette.
  That link now points to the package website.

## Submission

This is a new submission of opnca, a package for pharmacokinetic noncompartmental
analysis whose computations are written in Rust (with the 'extendr' bindings).

The submitted file is the vendored source package built by
`tools/build_release_packages.sh` (`opnca_<version>-vendored.tar.gz`, renamed to
`opnca_<version>.tar.gz`): it carries every Rust dependency in
`src/rust/vendor.tar.xz`, so the package installs without network access.

## Rust

The package follows the CRAN policy for packages using Rust
(<https://cran.r-project.org/web/packages/using_rust.html>):

* SystemRequirements: `Cargo (Rust's package manager), rustc >= 1.87.0, xz`.
  `configure` (through `tools/msrv.R`) looks for `cargo` and `rustc` on the PATH
  and in `~/.cargo/bin`, reports both versions before compiling, stops with
  installation instructions when they are missing or older than 1.87.0, and never
  tries to install them. A dedicated CI job builds the package with exactly
  rustc 1.87.0.
* All crates are vendored in `src/rust/vendor.tar.xz` (xz-compressed, as the
  policy asks) and built with `cargo build --locked --offline -j 2`, with
  `CARGO_HOME` inside the package build directory, so nothing is written to the
  user's home directory and no more than two jobs run. A CI job installs the
  tarball with the network cut off, from an empty Cargo home.
* The Cargo build directory, the Cargo home and the unpacked crate sources are
  removed after the build, and `cleanup` removes the generated Makevars.
  Installation does not regenerate or modify any R code.
* The authors, versions, licenses and repositories of all vendored crates are in
  `inst/AUTHORS`, generated from `Cargo.lock`, and DESCRIPTION's Authors@R
  credits them as copyright holders. `inst/COPYRIGHTS` summarizes all bundled
  third-party code.

## Bundled JavaScript and font

The optional browser application (`opnca_app()`) ships the unmodified minified
plotly.js cartesian bundle, version 2.35.2 (MIT), and the Inter font (SIL OFL
1.1), so that it works offline. `inst/COPYRIGHTS` gives the upstream source
repository and release for each, and Plotly, Inc. and the Inter Project Authors
are credited in Authors@R. The license notices the plotly.js bundle refers to
are shipped next to it.

## R CMD check results

0 errors | 0 warnings | 1 note

* New submission.

The source tarball is about 8.3 MB because it contains the vendored Rust
crates, which the Rust policy asks to be included instead of downloaded.

## Test environments

* GitHub Actions (cran-check.yaml), on the vendored tarball, with
  `--as-cran --run-donttest`, NOT_CRAN unset, and the PDF manual: Ubuntu 24.04
  (R-devel with the remote incoming checks, and R release), macOS 15 (R
  release), Windows Server 2025 (R release, without the PDF manual), and
  Ubuntu 24.04 with R 4.2.
* GitHub Actions also runs CRAN's DESCRIPTION spell check (aspell) and the
  URL checks of the built documentation (with 'xml2') on the R-devel leg.
* win-builder: R-devel and R-release.
* mac-builder: R release.
* R-hub: linux, macos, macos-arm64, windows, clang-asan, valgrind.

## Examples and tests

Examples that start the browser application, block on a server, or need Python
through 'reticulate' run only in interactive sessions (`@examplesIf
interactive()`). Tests that start a server or a child R process, or that use
Python, are skipped on CRAN. Every other example runs in a few seconds or less,
and the compiled code uses one thread.

## Scope

The package is for research use. Its description states that it is not
validated for clinical, diagnostic or regulatory use.
