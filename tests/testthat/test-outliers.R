make_outlier_cohort <- function() {
  # Mirrors crates/opnca-cli/tests/cli_stats_outliers.rs's fixture: 8 profiles on a
  # common monoexponential decline, with a deliberate point spike injected into S2 at
  # t=2.0 and a deliberate whole-trajectory scale-up injected into S5.
  times <- c(0, 1, 2, 4, 8, 12)
  rows <- list()
  n <- 1
  for (s in 0:7) {
    conc <- 10.0 * exp(-0.1 * times)
    if (s == 2) {
      conc[times == 2] <- 45.0 # massive spike
    }
    if (s == 5) {
      conc <- conc * 3.5
    }
    rows[[n]] <- data.frame(
      USUBJID = sprintf("S%d", s), ACTUAL_TIME = times, CONC = conc, DOSE = 100,
      ROUTE = "extravascular", stringsAsFactors = FALSE
    )
    n <- n + 1
  }
  do.call(rbind, rows)
}

test_that("point_outlier_rules constructs and honors NULL-disables-a-rule", {
  rules <- point_outlier_rules()
  expect_s3_class(rules, "opnca_outlier_rules")
  expect_equal(rules$zscore, 3.0)
  expect_equal(rules$max_curvature, 50.0)

  rules_no_zscore <- point_outlier_rules(zscore = NULL)
  expect_null(rules_no_zscore$zscore)

  expect_error(
    screen_outliers(make_outlier_cohort(), rules = list(zscore = 3.0)),
    "point_outlier_rules"
  )
})

test_that("screen_outliers flags an injected point spike and an injected trajectory shift", {
  data <- make_outlier_cohort()

  res <- screen_outliers(
    data,
    rules = point_outlier_rules(),
    trajectory_quantile = 0.90,
    metrics = c("auclast", "cmax"),
    loto_sensitivity = TRUE,
    engine = "tensor"
  )

  expect_s3_class(res, "opnca_outliers")
  expect_true(is.data.frame(res$observation_outliers))
  expect_true(is.data.frame(res$trajectory_outliers))
  expect_true(is.data.frame(res$metric_outliers))
  expect_true(is.data.frame(res$sensitivity_leverage))

  # The injected S2 spike at t=2.0 (C=45.0 against a ~8.2 baseline) must be caught as
  # a point-level trigger.
  spike_hits <- res$observation_outliers[
    res$observation_outliers$profile_id == "S2" &
      abs(res$observation_outliers$actual_time - 2.0) < 1e-6,
  ]
  expect_true(nrow(spike_hits) > 0)

  # The injected S5 whole-trajectory 3.5x scale-up must be caught at the trajectory
  # level, and print.opnca_outliers()'s summary count must reflect it (regression
  # check for the `sum(isTRUE(vector))` bug, which always evaluated to 0 because
  # isTRUE() only ever accepts a length-1 logical).
  s5_row <- res$trajectory_outliers[res$trajectory_outliers$profile_id == "S5", ]
  expect_equal(nrow(s5_row), 1)
  expect_true(s5_row$flagged_trajectory)

  n_traj_flagged <- sum(res$trajectory_outliers$flagged_trajectory, na.rm = TRUE)
  expect_true(n_traj_flagged >= 1)

  printed <- capture.output(print(res))
  expect_true(any(grepl(sprintf("Trajectory Outliers=%d", n_traj_flagged), printed)))
  expect_true(any(grepl("Flagged Trajectory Outliers:", printed)))
})

test_that("screen_outliers reference and tensor engines agree on flagged points", {
  data <- make_outlier_cohort()

  res_tensor <- screen_outliers(data, engine = "tensor")
  res_ref <- screen_outliers(data, engine = "reference")

  expect_equal(nrow(res_tensor$observation_outliers), nrow(res_ref$observation_outliers))
  expect_equal(
    sort(res_tensor$observation_outliers$profile_id),
    sort(res_ref$observation_outliers$profile_id)
  )
})
