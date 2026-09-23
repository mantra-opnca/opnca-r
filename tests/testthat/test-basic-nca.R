test_that("opnca calculates basic metrics bit-identically across engines", {
  pk_data <- data.frame(
    USUBJID = c(rep("P1", 5), rep("P2", 5)),
    ACTUAL_TIME = c(0, 1, 2, 4, 8, 0, 1, 2, 4, 8),
    CONC = c(0, 10, 5, 2.5, 0.625, 0, 20, 10, 5, 1.25),
    DOSE = rep(100, 10),
    ROUTE = rep("extravascular", 10),
    stringsAsFactors = FALSE
  )

  fit_tensor <- opnca(
    pk_data,
    engine = "tensor",
    metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life")
  )
  df_tensor <- as.data.frame(fit_tensor)

  fit_ref <- opnca(
    pk_data,
    engine = "reference",
    metrics = c("cmax", "tmax", "auclast", "lambda_z", "half_life")
  )
  df_ref <- as.data.frame(fit_ref)

  expect_s3_class(fit_tensor, "opnca_fit")
  expect_s3_class(fit_ref, "opnca_fit")

  expect_equal(df_tensor$profile_id, df_ref$profile_id)
  expect_equal(df_tensor$metric, df_ref$metric)
  expect_equal(df_tensor$value, df_ref$value, tolerance = 1e-10)

  # Check specific values for P1
  cmax_p1 <- df_tensor$value[df_tensor$profile_id == "P1" & df_tensor$metric == "cmax"]
  expect_equal(cmax_p1, 10.0)

  tmax_p1 <- df_tensor$value[df_tensor$profile_id == "P1" & df_tensor$metric == "tmax"]
  expect_equal(tmax_p1, 1.0)
})

test_that("validate_engines reports engine agreement", {
  pk_data <- data.frame(
    USUBJID = c(rep("P1", 5), rep("P2", 5)),
    ACTUAL_TIME = c(0, 1, 2, 4, 8, 0, 1, 2, 4, 8),
    CONC = c(0, 10, 5, 2.5, 0.625, 0, 20, 10, 5, 1.25),
    DOSE = rep(100, 10),
    ROUTE = rep("extravascular", 10),
    stringsAsFactors = FALSE
  )

  val <- validate_engines(pk_data)
  expect_true(is.data.frame(val))
  expect_true(all(val$match | val$status != "present"))
})

test_that("terminal_candidates returns evaluated suffix candidates", {
  pk_data <- data.frame(
    USUBJID = rep("P1", 5),
    ACTUAL_TIME = c(0, 1, 2, 4, 8),
    CONC = c(0, 10, 5, 2.5, 0.625),
    DOSE = rep(100, 5),
    ROUTE = rep("extravascular", 5),
    stringsAsFactors = FALSE
  )

  fit <- opnca(pk_data)
  cands <- terminal_candidates(fit)
  expect_true(is.data.frame(cands))
  expect_true(nrow(cands) >= 1)
  expect_true("adjusted_r2" %in% names(cands))
})

test_that("diagnostics extracts model and provenance fields", {
  pk_data <- data.frame(
    USUBJID = rep("P1", 5),
    ACTUAL_TIME = c(0, 1, 2, 4, 8),
    CONC = c(0, 10, 5, 2.5, 0.625),
    DOSE = rep(100, 5),
    ROUTE = rep("extravascular", 5),
    stringsAsFactors = FALSE
  )

  fit <- opnca(pk_data)
  diag <- diagnostics(fit)
  expect_true(is.data.frame(diag))
  expect_true("profile_id" %in% names(diag))
  expect_true("metric" %in% names(diag))
})

test_that("benchmark_opnca executes without error", {
  bench <- benchmark_opnca(
    engines = "tensor",
    profiles = 8L,
    samples = 12L,
    iterations = 2L
  )
  expect_true(is.data.frame(bench))
  expect_true(nrow(bench) >= 1)
  expect_true(all(bench$elapsed_ms > 0))
})

test_that("aumc_linear_rule defaults to the PKNCA/Phoenix trapezoid and the exact rule differs by h^2 dC / 6", {
  times <- c(0, 0.5, 1, 2, 4, 8)
  conc <- c(0, 4, 7, 9, 6, 2)
  pk_data <- data.frame(
    USUBJID = "P1", ACTUAL_TIME = times, CONC = conc, DOSE = 100,
    ROUTE = "extravascular", stringsAsFactors = FALSE
  )
  value_of <- function(fit) {
    df <- as.data.frame(fit)
    df$value[df$metric == "aumclast"]
  }
  fit_default <- opnca(pk_data, integration = "linear", metrics = "aumclast")
  fit_trap <- opnca(pk_data, integration = "linear", metrics = "aumclast",
                    aumc_linear_rule = "trapezoid-on-moment")
  fit_exact <- opnca(pk_data, integration = "linear", metrics = "aumclast",
                     aumc_linear_rule = "exact-piecewise-linear")
  fit_ref_exact <- opnca(pk_data, integration = "linear", metrics = "aumclast",
                         aumc_linear_rule = "exact-piecewise-linear", engine = "reference")

  h <- diff(times)
  trapezoid <- sum(h * (head(times, -1) * head(conc, -1) + tail(times, -1) * tail(conc, -1)) / 2)
  gap <- sum(h^2 * diff(conc) / 6)

  expect_identical(fit_default$call_args$aumc_linear_rule, "trapezoid-on-moment")
  expect_equal(value_of(fit_default), trapezoid, tolerance = 1e-12)
  expect_equal(value_of(fit_trap), value_of(fit_default))
  expect_equal(value_of(fit_trap) - value_of(fit_exact), gap, tolerance = 1e-12)
  expect_equal(value_of(fit_exact), value_of(fit_ref_exact), tolerance = 1e-12)
  expect_error(opnca(pk_data, metrics = "aumclast", aumc_linear_rule = "simpson"))
})
