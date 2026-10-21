test_that("exposure_engine = 'blocked' reports what 'fused' reports", {
  # 13 profiles (not a multiple of the block width of 8), different lengths, one missing sample
  set.seed(7)
  d <- do.call(rbind, lapply(1:13, function(p) {
    n <- 6 + p %% 5
    t <- cumsum(c(0, runif(n - 1, 0.3, 2)))
    ke <- 0.08 + 0.02 * (p %% 4)
    data.frame(USUBJID = sprintf("P%02d", p), ACTUAL_TIME = t,
               CONC = 40 * (exp(-ke * t) - exp(-1.5 * t)) * exp(rnorm(n, 0, 0.05)),
               DOSE = 100, ROUTE = "extravascular")
  }))
  d$MISSING <- FALSE
  d$MISSING[d$USUBJID == "P04"][3] <- TRUE
  m <- c("cmax", "tmax", "auclast", "aumclast", "lambda_z", "half_life", "aucinf_obs")
  fused <- as.data.frame(opnca(d, metrics = m, missing = "MISSING", exposure_engine = "fused")$results)
  blocked_fit <- opnca(d, metrics = m, missing = "MISSING", exposure_engine = "blocked")
  blocked <- as.data.frame(blocked_fit$results)
  expect_identical(fused$profile_id, blocked$profile_id)
  expect_identical(fused$metric, blocked$metric)
  expect_identical(fused$status, blocked$status)
  expect_equal(blocked$value, fused$value, tolerance = 1e-12)
  expect_identical(blocked_fit$call_args$exposure_engine, "blocked")
})

test_that("exposure_engine = 'blocked' is rejected where it does not apply", {
  d <- data.frame(USUBJID = rep(c("A", "B"), each = 5), ACTUAL_TIME = rep(c(0, 1, 2, 4, 8), 2),
                  CONC = c(0, 8, 6, 3, 1, 0, 9, 7, 3, 1), DOSE = 100, ROUTE = "extravascular")
  expect_error(opnca(d, engine = "reference", exposure_engine = "blocked"), "only applies")
  expect_error(opnca(d, exposure_engine = "other"), "should be one of")
})
