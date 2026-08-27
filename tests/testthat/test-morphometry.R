test_that("opnca_morphometry fits cohort shape manifold and generates continuous curves", {
  pk_data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6), rep("P3", 6)),
    ACTUAL_TIME = rep(c(0, 1, 2, 4, 8, 12), 3),
    CONC = c(
      0, 10.2, 8.5, 4.2, 1.8, 0.7,
      0, 12.1, 9.8, 5.1, 2.2, 0.9,
      0, 9.8, 7.9, 3.9, 1.6, 0.6
    ),
    DOSE = rep(100, 18),
    ROUTE = rep("extravascular", 18),
    stringsAsFactors = FALSE
  )

  res <- opnca_morphometry(
    pk_data,
    base_smoothing_penalty = 12.0,
    correlation_length_scale = 0.20,
    mcmc_draws = 10L,
    dense_points = 30L
  )

  expect_s3_class(res, "opnca_morphometry")
  expect_true(is.data.frame(res$exposures))
  expect_true(is.data.frame(res$curves))
  expect_true(is.data.frame(res$attributions))

  # Check exposures
  expect_true("Cmax" %in% res$exposures$metric)
  expect_true("AucLast" %in% res$exposures$metric)
  expect_equal(length(unique(res$exposures$subject)), 3)

  # Check curves
  expect_true(nrow(res$curves) >= 90) # 3 profiles * 30 points
  expect_true("reconstructed_mean" %in% names(res$curves))
  expect_true("reconstructed_interval_lower" %in% names(res$curves))
  expect_true("reconstructed_interval_upper" %in% names(res$curves))

  # Check attributions
  expect_equal(nrow(res$attributions), 3)
  expect_true("detected_tmax" %in% names(res$attributions))
  expect_true("peak_dimensionless_curvature" %in% names(res$attributions))
})
