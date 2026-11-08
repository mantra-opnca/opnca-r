# Caller-declared unit labels (mantra-opnca/opnca#71, mantra-opnca/opnca-r#32).
# Labels are display/provenance metadata only: nothing is converted, estimates and
# `plan_hash` never move, `input_hash` does. The core owns the composition rules and the
# validation; these tests check the contract R exposes.

cohort <- function() read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))

custom_units <- function() opnca_units("nmol/L", "day", "µg/kg")

unit_of <- function(fit) {
  res <- as.data.frame(fit)
  stats::setNames(res$unit[!duplicated(res$metric)], res$metric[!duplicated(res$metric)])
}

read_manifest_text <- function(path) {
  paste(readLines(path, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
}

find_repo_root <- function() {
  dir <- getwd()
  repeat {
    if (file.exists(file.path(dir, "validation", "censoring", "terminal_blq.csv"))) {
      return(dir)
    }
    parent <- dirname(dir)
    if (identical(parent, dir)) {
      return(NULL)
    }
    dir <- parent
  }
}

# ---- the constructor and the shared validator ------------------------------------------

test_that("opnca_units() defaults reproduce the historical labels", {
  u <- opnca_units()
  expect_s3_class(u, "opnca_units")
  expect_identical(unclass(u), list(concentration = "ng/mL", time = "h", dose = "mg"))
  expect_output(print(u), "concentration = ng/mL, time = h, dose = mg")
})

test_that("labels are trimmed and keep case and Unicode", {
  u <- opnca_units("  µg/L ", "Day\t", " mg/kg")
  expect_identical(u$concentration, "µg/L")
  expect_identical(u$time, "Day")
  expect_identical(u$dose, "mg/kg")
  expect_identical(opnca_units(concentration = "ng / mL")$concentration, "ng / mL")
})

test_that("invalid labels are rejected with a message naming the role", {
  expect_error(opnca_units(concentration = ""), "units\\$concentration must not be empty")
  expect_error(opnca_units(time = "  \t"), "units\\$time must not be empty")
  expect_error(opnca_units(dose = NA_character_), "units\\$dose must not be NA")
  expect_error(opnca_units(dose = c("mg", "g")), "units\\$dose must be a single string")
  expect_error(opnca_units(time = 1), "units\\$time must be a single string")
  expect_error(opnca_units(concentration = NULL), "units\\$concentration must be a single string")
  expect_error(opnca_units(dose = "mg\nkg"), "units\\$dose must not contain control characters")
  expect_error(opnca_units(time = "h\001"), "control characters")
  expect_error(opnca_units(time = "h\u0085x"), "control characters")
  expect_error(opnca_units(concentration = strrep("x", 65L)), "65 characters long; the limit is 64")
  expect_identical(opnca_units(concentration = strrep("µ", 64L))$concentration,
                   strrep("µ", 64L))
})

test_that("a plain list is accepted only when it names exactly the three roles", {
  ok <- .opnca_check_units(list(dose = " mg/kg ", concentration = "nmol/L", time = "day"))
  expect_s3_class(ok, "opnca_units")
  expect_identical(ok$dose, "mg/kg")
  for (bad in list(
    list("ng/mL", "h", "mg"),
    list(concentration = "ng/mL", time = "h"),
    list(concentration = "ng/mL", time = "h", dose = "mg", extra = "x"),
    list(concentration = "ng/mL", "h", dose = "mg"),
    "ng/mL",
    NULL
  )) {
    expect_error(.opnca_check_units(bad), "opnca_units\\(\\)")
  }
  # An object edited after construction is validated again.
  tampered <- opnca_units()
  tampered$time <- ""
  expect_error(.opnca_check_units(tampered), "units\\$time must not be empty")
})

# ---- calculation -----------------------------------------------------------------------

test_that("opnca() composes derived labels from the declared ones without touching values", {
  metrics <- c("cmax", "tmax", "auclast", "aumclast", "lambda_z", "half_life",
               "cl_f", "vz_f", "cmax_dn", "auclast_dn", "pct_auc_extrapolated")
  fit <- opnca(cohort(), metrics = metrics, units = custom_units())
  u <- unit_of(fit)
  expect_identical(u[["cmax"]], "nmol/L")
  expect_identical(u[["tmax"]], "day")
  expect_identical(u[["half_life"]], "day")
  expect_identical(u[["auclast"]], "nmol/L*day")
  expect_identical(u[["aumclast"]], "nmol/L*day^2")
  expect_identical(u[["lambda_z"]], "1/day")
  expect_identical(u[["cl_f"]], "µg/kg/(nmol/L*day)")
  expect_identical(u[["vz_f"]], "µg/kg/nmol/L")
  expect_identical(u[["cmax_dn"]], "nmol/L/µg/kg")
  expect_identical(u[["auclast_dn"]], "nmol/L*day/µg/kg")
  expect_identical(u[["pct_auc_extrapolated"]], "%")

  # The example from the issue: ug/L, min, mg/kg.
  expect_identical(
    unit_of(opnca(cohort(), metrics = c("cmax", "auclast", "lambda_z", "cl_f"),
                  units = opnca_units("µg/L", "min", "mg/kg"))),
    c(cmax = "µg/L", auclast = "µg/L*min", lambda_z = "1/min",
      cl_f = "mg/kg/(µg/L*min)")
  )
})

test_that("omitting units, or declaring the defaults, changes nothing", {
  metrics <- c("cmax", "auclast", "cl_f")
  a <- as.data.frame(opnca(cohort(), metrics = metrics))
  b <- as.data.frame(opnca(cohort(), metrics = metrics, units = opnca_units()))
  expect_identical(a, b)
  expect_identical(unit_of(opnca(cohort(), metrics = metrics))[["cl_f"]], "mg/(ng/mL*h)")
})

test_that("label-only changes keep estimates and plan_hash and change input_hash, on every engine", {
  metrics <- c("cmax", "auclast", "lambda_z", "cl_f")
  runs <- list(
    tensor = list(engine = "tensor"),
    rolling = list(engine = "reference", reference_terminal = "rolling"),
    refit = list(engine = "reference", reference_terminal = "refit")
  )
  custom <- list()
  for (nm in names(runs)) {
    args <- c(list(cohort(), metrics = metrics), runs[[nm]])
    d <- as.data.frame(do.call(opnca, args))
    cu <- as.data.frame(do.call(opnca, c(args, list(units = custom_units()))))
    custom[[nm]] <- cu
    expect_identical(d$value, cu$value, info = nm)
    expect_identical(d$status, cu$status, info = nm)
    expect_identical(d$plan_hash, cu$plan_hash, info = nm)
    expect_true(all(d$input_hash != cu$input_hash), info = nm)
  }
  # All three engines label the same batch identically.
  expect_identical(custom$tensor$unit, custom$rolling$unit)
  expect_identical(custom$tensor$unit, custom$refit$unit)
})

test_that("chunked and unchunked calculations carry identical labels", {
  d <- cohort()
  n <- length(unique(d$USUBJID))
  skip_if(n < 3L, "cohort too small to chunk")
  whole <- as.data.frame(opnca(d, metrics = c("cmax", "auclast", "cl_f"), units = custom_units(),
                               max_memory_mb = NULL))
  chunked <- as.data.frame(opnca(d, metrics = c("cmax", "auclast", "cl_f"), units = custom_units(),
                                 chunk_size = 2L))
  expect_identical(whole$unit, chunked$unit)
  expect_identical(whole$value, chunked$value)
  # `input_hash` is per chunk (each chunk is its own batch), so it is not compared here.
})

test_that("grouped summaries keep rows with different labels apart", {
  d <- cohort()
  a <- opnca(d, metrics = "cmax", units = opnca_units("ng/mL", "h", "mg"))
  b <- opnca(d, metrics = "cmax", units = custom_units())
  expect_identical(unique(summary(b)$unit), "nmol/L")
  # Rows from two labelled runs in one object are never pooled.
  pooled <- a
  pooled$results <- Map(c, a$results, b$results)
  s <- summary(pooled)
  expect_setequal(unique(s$unit), c("ng/mL", "nmol/L"))
  expect_true(all(table(s$unit) == sum(s$unit == "ng/mL")))
})

test_that("censored and multiple-imputation rows keep the labels and their estimand", {
  root <- find_repo_root()
  skip_if(is.null(root), "Repo root with validation files not found")
  u <- opnca_units("nmol/L", "day", "mg")

  df <- read.csv(file.path(root, "validation", "censoring", "terminal_blq.csv"),
                 stringsAsFactors = FALSE)
  df$CONC[is.na(df$CONC)] <- 0.0
  df$BLQ <- as.logical(df$BLQ)
  cens <- as.data.frame(opnca(df, lloq = "LLOQ", blq = "BLQ",
                              model = blq_model("censored_lognormal"), units = u))
  expect_true(all(c("model_assisted", "observed_only") %in% cens$estimand))
  expect_true(all(cens$unit[cens$metric == "auclast"] == "nmol/L*day"))
  expect_true(all(cens$unit[cens$metric == "lambda_z"] == "1/day"))

  mi_df <- read.csv(file.path(root, "validation", "imputation", "occasion_missing.csv"),
                    stringsAsFactors = FALSE)
  mi_df$MISSING <- as.logical(mi_df$MISSING)
  mi <- as.data.frame(opnca(
    mi_df, nominal_time = "NOMINAL_TIME", missing = "MISSING",
    missingness = "multiple-imputation",
    imputation = imputation_model("occasion_lognormal", replicates = 10L,
                                  sensitivity_shifts = c(-0.5, 0.0, 0.5)),
    units = u
  ))
  expect_true(all(c("multiple_imputation", "observed_only") %in% mi$estimand))
  expect_true(all(mi$unit[mi$metric == "cmax"] == "nmol/L"))
})

test_that("a fit remembers its labels, and terminal_candidates() reuses them", {
  fit <- opnca(cohort(), metrics = "lambda_z", units = custom_units())
  expect_identical(fit$call_args$units, custom_units())
  expect_s3_class(terminal_candidates(fit), "data.frame")
  # A fit recorded before `units` existed still works.
  old <- fit
  old$call_args$units <- NULL
  expect_s3_class(terminal_candidates(old), "data.frame")
})

# ---- tensors ---------------------------------------------------------------------------

test_that("opnca_tensors() records the labels, prints them and round-trips the manifest", {
  x <- opnca_tensors(cohort(), stage = "both", units = custom_units())
  for (snap in list(x$input, x$prepared)) {
    expect_identical(snap$metadata$units$concentration, "nmol/L")
    expect_identical(snap$metadata$units$time, "day")
    expect_identical(snap$metadata$units$dose, "µg/kg")
  }
  expect_output(print(x$prepared), "concentration = nmol/L, time = day, dose = µg/kg")

  path <- file.path(tempdir(), "units-roundtrip.npz")
  on.exit(unlink(c(path, sub("\\.npz$", ".manifest.json", path))), add = TRUE)
  written <- write_opnca_tensors(x, path)
  manifest <- read_manifest_text(sub("\\.npz$", ".manifest.json", path))
  expect_match(manifest, "\"concentration\": ?\"nmol/L\"")
  expect_match(manifest, "\"time\": ?\"day\"")
  expect_match(manifest, "\"dose\": ?\"µg/kg\"")
  expect_true(file.exists(path))
  expect_identical(
    opnca_tensors(cohort())$input$metadata$units,
    list(concentration = "ng/mL", time = "h", dose = "mg")
  )
})

# ---- other entry points ----------------------------------------------------------------

test_that("outlier, bioequivalence, morphometry and validation paths accept the labels", {
  u <- custom_units()
  base <- screen_outliers(cohort(), metrics = c("auclast", "cmax"))
  lab <- screen_outliers(cohort(), metrics = c("auclast", "cmax"), units = u)
  expect_identical(as.data.frame(base), as.data.frame(lab))
  expect_identical(lab$call_args$units, u)

  be <- read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
  be_base <- opnca_bioequivalence(be, design = "2x2")
  be_lab <- opnca_bioequivalence(be, design = "2x2", units = u)
  expect_identical(as.data.frame(be_base), as.data.frame(be_lab))
  expect_identical(be_lab$call_args$units, u)

  morph <- opnca_morphometry(cohort(), mcmc_draws = 5L, dense_points = 20L, units = u)
  expect_s3_class(morph, "opnca_morphometry")

  expect_true(all(validate_engines(cohort(), units = u)$agree))
})

test_that("invalid units fail before the Rust call, in every entry point", {
  bad <- list(concentration = "", time = "h", dose = "mg")
  expect_error(opnca(cohort(), units = bad), "units\\$concentration must not be empty")
  expect_error(opnca_tensors(cohort(), units = bad), "units\\$concentration")
  expect_error(screen_outliers(cohort(), units = bad), "units\\$concentration")
  expect_error(opnca_bioequivalence(cohort(), units = bad), "units\\$concentration")
  expect_error(opnca_morphometry(cohort(), units = bad), "units\\$concentration")
  expect_error(validate_engines(cohort(), units = bad), "units\\$concentration")
  expect_error(opnca(cohort(), units = "ng/mL"), "created with opnca_units\\(\\)")
  expect_error(opnca(cohort(), units = list("ng/mL", "h", "mg")), "exactly concentration, time and dose")
})

test_that("unit columns are never read: data-format helpers still only report them", {
  d <- cohort()
  d$PCSTRESU <- "ug/mL"
  fit <- opnca(d, metrics = "cmax")
  expect_identical(unit_of(fit)[["cmax"]], "ng/mL")
})
