find_repo_root <- function() {
  dir <- getwd()
  repeat {
    if (file.exists(file.path(dir, "validation", "censoring", "terminal_blq.csv"))) {
      return(dir)
    }
    parent <- dirname(dir)
    # dirname() of a filesystem root is a fixed point on every platform this
    # runs on ("/" on Unix, "C:/" on Windows) - checking for it directly is
    # what makes this loop terminate correctly everywhere. The previous
    # `dir != "/"` check was Unix-only: on Windows dirname("C:/") returns
    # "C:/" again, so that condition was never false and this spun forever
    # (confirmed: this is what was actually hanging "checking tests" on
    # Windows CI, not a genuine deadlock - real, growing CPU time, just an
    # infinite loop that never returns).
    if (identical(parent, dir)) {
      return(NULL)
    }
    dir <- parent
  }
}

test_that("blq_model censored_lognormal fits terminal censoring dataset", {
  root <- find_repo_root()
  skip_if(is.null(root), "Repo root with validation files not found")

  csv_path <- file.path(root, "validation", "censoring", "terminal_blq.csv")
  df <- read.csv(csv_path, stringsAsFactors = FALSE)
  # Replace empty CONC with 0 for BLQ rows
  df$CONC[is.na(df$CONC)] <- 0.0
  df$BLQ <- as.logical(df$BLQ)

  fit <- opnca(
    df,
    lloq = "LLOQ",
    blq = "BLQ",
    model = blq_model("censored_lognormal"),
    engine = "tensor"
  )
  res <- as.data.frame(fit)

  expect_s3_class(fit, "opnca_fit")
  expect_true(any(res$estimand == "model_assisted"))
  expect_true(any(res$estimand == "observed_only"))

  diag <- diagnostics(fit)
  expect_true("optimizer_converged" %in% names(diag))
})

test_that("imputation_model occasion_lognormal performs multiple imputation", {
  root <- find_repo_root()
  skip_if(is.null(root), "Repo root with validation files not found")

  csv_path <- file.path(root, "validation", "imputation", "occasion_missing.csv")
  df <- read.csv(csv_path, stringsAsFactors = FALSE)
  df$MISSING <- as.logical(df$MISSING)

  fit <- opnca(
    df,
    nominal_time = "NOMINAL_TIME",
    missing = "MISSING",
    missingness = "multiple-imputation",
    imputation = imputation_model(
      "occasion_lognormal",
      replicates = 10L,
      sensitivity_shifts = c(-0.5, 0.0, 0.5)
    ),
    engine = "tensor"
  )
  res <- as.data.frame(fit)

  expect_s3_class(fit, "opnca_fit")
  expect_true(any(res$estimand == "multiple_imputation"))
  expect_true(any(res$estimand == "observed_only"))

  diag <- diagnostics(fit)
  expect_true("between_imputation_sd" %in% names(diag))
})
