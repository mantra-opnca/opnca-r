test_that("opnca_sampling_design proposes n_samples points within bounds for a single prior", {
  priors <- data.frame(
    dose = 100, clearance = 5, volume = 20, ka = 1.5, bioavailability = 1.0
  )
  res <- opnca_sampling_design(priors, n_samples = 6, min_time = 0, max_time = 24)

  expect_s3_class(res, "opnca_sampling_design")
  expect_length(res$optimal_times, 6)
  expect_equal(res$optimal_times[1], 0, tolerance = 1e-9)
  expect_true(res$optimal_times[6] <= 24 + 1e-6)
  expect_true(all(diff(res$optimal_times) >= 0.25 - 1e-6))
  expect_equal(nrow(res$diagnostics), 1)
  # Trapezoidal AUC on the proposed design should closely recover the closed-form
  # true AUC = dose*F/CL = 100/5 = 20.
  expect_equal(res$diagnostics$achieved_auc, 20, tolerance = 0.05)
})

test_that("opnca_sampling_design supports IV bolus scenarios via NA ka", {
  priors <- data.frame(dose = 100, clearance = 5, volume = 20, ka = NA_real_)
  res <- opnca_sampling_design(priors, n_samples = 5, min_time = 0, max_time = 12)

  expect_s3_class(res, "opnca_sampling_design")
  expect_equal(res$diagnostics$true_tmax, 0, tolerance = 1e-9)
  expect_equal(res$diagnostics$true_cmax, 100 / 20, tolerance = 1e-9)
})

test_that("opnca_sampling_design averages robustly across multiple prior scenarios", {
  priors <- data.frame(
    dose = c(100, 100),
    clearance = c(5, 7),
    volume = c(20, 22),
    ka = c(1.5, 0.9),
    bioavailability = c(1.0, 1.0)
  )
  res <- opnca_sampling_design(priors, n_samples = 6, min_time = 0, max_time = 24)

  expect_equal(nrow(res$diagnostics), 2)
  expect_true(all(res$diagnostics$auc_relative_error < 0.1))
})

test_that("opnca_sampling_design's weight_cmax term pulls a sample toward Tmax", {
  priors <- data.frame(dose = 100, clearance = 5, volume = 20, ka = 1.5, bioavailability = 1.0)

  auc_only <- opnca_sampling_design(
    priors, n_samples = 5, min_time = 0, max_time = 24,
    weight_auc = 1.0, weight_cmax = 0.0
  )
  cmax_focused <- opnca_sampling_design(
    priors, n_samples = 5, min_time = 0, max_time = 24,
    weight_auc = 0.0, weight_cmax = 1.0
  )

  true_tmax <- auc_only$diagnostics$true_tmax
  closest_dist <- function(times) min(abs(times - true_tmax))

  expect_true(closest_dist(cmax_focused$optimal_times) <= closest_dist(auc_only$optimal_times) + 1e-6)
})
