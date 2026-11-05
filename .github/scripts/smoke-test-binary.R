#!/usr/bin/env Rscript
# Smoke-tests a prebuilt binary package the way a user without a Rust
# toolchain installs it:
#
#   install.packages("<asset>", repos = NULL)   # no type=, no compilation
#   library(opnca)
#   opnca() on the bundled theoph_sample.csv
#
# Usage: Rscript .github/scripts/smoke-test-binary.R <asset> <scratch-library>
#
# Run it with Cargo, rustc and Rtools off PATH (the release workflow sanitises
# PATH first). This script fails if either compiler is still visible, so a
# binary that "works" only because the runner can build it is not accepted.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("usage: smoke-test-binary.R <asset> <scratch-library>", call. = FALSE)
asset <- normalizePath(args[1], mustWork = TRUE)
lib <- args[2]

fail <- function(...) {
  message("SMOKE TEST FAILED: ", ...)
  quit(status = 1L, save = "no")
}

for (tool in c("cargo", "rustc")) {
  if (nzchar(Sys.which(tool))) {
    fail("`", tool, "` is on PATH (", Sys.which(tool), "); run with a toolchain-free PATH")
  }
}

dir.create(lib, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(normalizePath(lib), .libPaths()))

install.packages(asset, repos = NULL, lib = lib)

if (!requireNamespace("opnca", lib.loc = lib, quietly = TRUE)) {
  fail("opnca did not install into ", lib)
}
suppressPackageStartupMessages(library(opnca, lib.loc = lib))

built <- packageDescription("opnca", lib.loc = lib)$Built
message("Installed opnca ", as.character(packageVersion("opnca", lib.loc = lib)), " (", built, ")")
if (!grepl("^R ", built)) fail("DESCRIPTION has no Built field; this is not a binary package")

path <- system.file("extdata", "theoph_sample.csv", package = "opnca", lib.loc = lib)
if (!nzchar(path)) fail("theoph_sample.csv is missing from the installed package")

df <- read.csv(path, stringsAsFactors = FALSE)
fit <- opnca(
  df,
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC",
  dose = "DOSE", route = "ROUTE"
)
out <- as.data.frame(fit)
if (!is.data.frame(out) || nrow(out) == 0L) fail("opnca() returned no results")
# results are long format: one row per profile and metric
metrics <- tolower(as.character(out$metric))
if (!"cmax" %in% metrics) {
  fail("no Cmax among the returned metrics: ", paste(unique(metrics), collapse = ", "))
}
cmax <- out[metrics == "cmax" & out$status == "ok", "value"]
if (!length(cmax) || !all(is.finite(cmax)) || !all(cmax > 0)) fail("Cmax values are not finite and positive")
message("opnca() returned ", nrow(out), " rows for ", length(unique(df$USUBJID)), " profiles")
message("SMOKE TEST OK")
