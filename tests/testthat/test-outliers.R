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

test_that("scale = 'log' excludes a true zero and a BLQ point from screening, without corrupting other statistics", {
  data <- make_outlier_cohort()
  data$BLQ <- FALSE
  # S0's t=0.0 point is a genuine true zero (predose); S1's t=1.0 point is an
  # explicit BLQ.
  data$CONC[data$USUBJID == "S0" & abs(data$ACTUAL_TIME - 0.0) < 1e-6] <- 0.0
  data$BLQ[data$USUBJID == "S1" & abs(data$ACTUAL_TIME - 1.0) < 1e-6] <- TRUE

  res_log <- screen_outliers(
    data,
    blq_col = "BLQ",
    scale = "log",
    rules = point_outlier_rules(),
    engine = "tensor"
  )
  res_log_ref <- screen_outliers(
    data,
    blq_col = "BLQ",
    scale = "log",
    rules = point_outlier_rules(),
    engine = "reference"
  )

  expect_equal(nrow(res_log$observation_outliers), nrow(res_log_ref$observation_outliers))
  expect_equal(
    sort(res_log$observation_outliers$profile_id),
    sort(res_log_ref$observation_outliers$profile_id)
  )

  # Neither the true-zero predose point nor the explicit BLQ point can ever appear as
  # an observation trigger under log scale.
  zero_or_blq_hits <- res_log$observation_outliers[
    (res_log$observation_outliers$profile_id == "S0" &
      abs(res_log$observation_outliers$actual_time - 0.0) < 1e-6) |
      (res_log$observation_outliers$profile_id == "S1" &
        abs(res_log$observation_outliers$actual_time - 1.0) < 1e-6),
  ]
  expect_equal(nrow(zero_or_blq_hits), 0)

  # The known S2 spike at t=2.0 must still be caught on the log scale.
  spike_hits <- res_log$observation_outliers[
    res_log$observation_outliers$profile_id == "S2" &
      abs(res_log$observation_outliers$actual_time - 2.0) < 1e-6,
  ]
  expect_true(nrow(spike_hits) > 0)
})

test_that("bias_sensitivity reports a design-independent cohort geometric/arithmetic mean sensitivity", {
  data <- make_outlier_cohort()

  res <- screen_outliers(
    data,
    metrics = c("auclast", "tmax"),
    bias_sensitivity = TRUE,
    engine = "tensor"
  )
  res_ref <- screen_outliers(
    data,
    metrics = c("auclast", "tmax"),
    bias_sensitivity = TRUE,
    engine = "reference"
  )

  expect_true(is.data.frame(res$bias_sensitivity))
  expect_setequal(unique(res$bias_sensitivity$metric), c("auclast", "tmax"))
  expect_setequal(res$bias_sensitivity$mean_kind, c("geometric", "arithmetic"))

  auc_rows <- res$bias_sensitivity[res$bias_sensitivity$metric == "auclast", ]
  expect_true(all(auc_rows$mean_kind == "geometric"))
  expect_true(all(is.finite(auc_rows$cohort_mean)))
  expect_true(nrow(auc_rows) > 0)

  # Tmax's per-point derivative is always zero (a selection, not a smooth function of
  # any single concentration): exactly one placeholder row reports its cohort_mean
  # (finite) with no associated sample (profile_id == "").
  tmax_rows <- res$bias_sensitivity[res$bias_sensitivity$metric == "tmax", ]
  expect_equal(nrow(tmax_rows), 1)
  expect_equal(tmax_rows$profile_id, "")
  expect_true(is.finite(tmax_rows$cohort_mean))
  expect_true(is.na(tmax_rows$d_mean_d_conc))

  expect_equal(nrow(res$bias_sensitivity), nrow(res_ref$bias_sensitivity))
  if (nrow(res$bias_sensitivity) > 0) {
    expect_equal(
      res$bias_sensitivity$d_mean_d_conc,
      res_ref$bias_sensitivity$d_mean_d_conc,
      tolerance = 1e-8
    )
  }

  # Disabling it drops the tier entirely.
  res_off <- screen_outliers(data, bias_sensitivity = FALSE, engine = "tensor")
  expect_null(res_off$bias_sensitivity)
})

test_that("screen_outliers AUC quantities follow the integration rule and reject unsupported metrics", {
  cohort <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
  values <- function(rule) {
    fit <- screen_outliers(cohort, metrics = c("auclast", "cmax"), integration = rule)
    fit$sensitivity_leverage[fit$sensitivity_leverage$metric == "auclast", "point_derivative"]
  }
  expect_false(isTRUE(all.equal(values("linear"), values("linear-up-log-down"))))
  for (rule in c("linear", "log-down", "linear-up-log-down")) {
    t <- screen_outliers(cohort, integration = rule, engine = "tensor")
    r <- screen_outliers(cohort, integration = rule, engine = "reference")
    expect_equal(t$sensitivity_leverage$point_derivative, r$sensitivity_leverage$point_derivative,
                 tolerance = 1e-8, info = rule)
    expect_equal(t$trajectory_outliers$max_loto_auc_swing, r$trajectory_outliers$max_loto_auc_swing,
                 tolerance = 1e-8, info = rule)
  }
  expect_error(screen_outliers(cohort, metrics = "lambda_z"), "not supported")
  expect_error(screen_outliers(cohort, missingness = "multiple-imputation"), "should be one of")
})

# ---- group_by: compare within groups (opnca#72, opnca-r#55) ------------------------------

grouped_sample <- function() {
  # 12 profiles, DOSE 10 (S01-S06), 20 (S07-S09) and 40 (S10-S12).
  read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}

test_that("group_by = NULL leaves the result structure untouched", {
  res <- screen_outliers(make_outlier_cohort())
  expect_null(res$strata)
  expect_null(res$strata_status)
  expect_null(res$call_args$group_by)
  expect_false("stratum" %in% names(res$observation_outliers))
  expect_false("stratum" %in% names(res$trajectory_outliers))
  expect_identical(
    names(res),
    c("observation_outliers", "trajectory_outliers", "metric_outliers",
      "sensitivity_leverage", "bias_sensitivity", "call_args")
  )
})

test_that("group_by fits the cohort-relative tiers within each group and labels the rows", {
  d <- grouped_sample()
  res <- screen_outliers(d, group_by = "DOSE", metrics = c("auclast", "cmax"))

  expect_equal(res$strata$stratum, c("DOSE=10", "DOSE=20", "DOSE=40"))
  expect_equal(res$strata$n_profiles, c(6L, 3L, 3L))
  expect_equal(res$call_args$group_by, "DOSE")

  obs <- res$observation_outliers
  expect_true(all(c("stratum", "stratum_n_profiles") %in% names(obs)))
  expect_gt(nrow(obs), 0)
  size <- c("DOSE=10" = 6L, "DOSE=20" = 3L, "DOSE=40" = 3L)
  expect_equal(obs$stratum_n_profiles, unname(size[obs$stratum]))
  # The profile identity is the pooled one, so a row's profile belongs to its stratum.
  dose_of <- tapply(d$DOSE, d$USUBJID, unique)
  expect_equal(obs$stratum, paste0("DOSE=", dose_of[obs$profile_id]), ignore_attr = TRUE)

  traj <- res$trajectory_outliers
  expect_equal(nrow(traj), 12L)
  expect_true(all(traj$stratum_status == "computed"))
  expect_true(all(c("stratum", "stratum_n_profiles", "stratum_status") %in% names(res$bias_sensitivity)))
  expect_true(all(c("stratum", "stratum_n_profiles") %in% names(res$metric_outliers)))

  status <- res$strata_status
  expect_true(all(c("observation", "trajectory", "metric", "bias_sensitivity") %in% status$tier))
  expect_true(all(status$status == "computed"))
})

test_that("grouped tensor and reference engines agree", {
  d <- grouped_sample()
  a <- screen_outliers(d, group_by = "DOSE", engine = "tensor")
  b <- screen_outliers(d, group_by = "DOSE", engine = "reference")
  key <- function(x) sort(paste(x$profile_id, x$actual_time, x$rule, x$stratum))
  expect_equal(key(a$observation_outliers), key(b$observation_outliers))
  expect_equal(a$trajectory_outliers$flagged_trajectory, b$trajectory_outliers$flagged_trajectory)
  expect_equal(a$strata, b$strata)
  expect_equal(
    sort(paste(a$metric_outliers$metric, a$metric_outliers$profile_id, a$metric_outliers$rule)),
    sort(paste(b$metric_outliers$metric, b$metric_outliers$profile_id, b$metric_outliers$rule))
  )
})

test_that("one group reproduces the pooled screen", {
  d <- grouped_sample()
  d$ALL <- "everyone"
  pooled <- screen_outliers(d)
  one <- screen_outliers(d, group_by = "ALL")
  key <- function(x) sort(paste(x$profile_id, x$actual_time, x$rule))
  expect_equal(key(pooled$observation_outliers), key(one$observation_outliers))
  expect_equal(pooled$trajectory_outliers$flagged_trajectory, one$trajectory_outliers$flagged_trajectory)
  expect_equal(pooled$trajectory_outliers$mahalanobis_distance, one$trajectory_outliers$mahalanobis_distance)
  expect_equal(nrow(pooled$metric_outliers), nrow(one$metric_outliers))
})

test_that("curvature and leave-one-timepoint-out do not depend on grouping", {
  d <- grouped_sample()
  pooled <- screen_outliers(d)
  grouped <- screen_outliers(d, group_by = "DOSE")
  expect_equal(pooled$sensitivity_leverage, grouped$sensitivity_leverage)
  expect_equal(pooled$trajectory_outliers$max_loto_auc_swing, grouped$trajectory_outliers$max_loto_auc_swing)
  curv <- function(x) {
    o <- x$observation_outliers
    o <- o[grepl("^KineticCurvature", o$rule), c("profile_id", "actual_time", "test_statistic")]
    o[order(o$profile_id, o$actual_time), ]
  }
  expect_gt(nrow(curv(pooled)), 0)
  expect_equal(curv(pooled), curv(grouped), ignore_attr = TRUE)
})

test_that("small groups are reported as not screened, never pooled", {
  d <- grouped_sample()
  d$DOSE[d$USUBJID == "S12"] <- 80
  res <- screen_outliers(d, group_by = "DOSE")
  expect_equal(res$strata$n_profiles, c(6L, 3L, 2L, 1L))

  st <- res$strata_status
  traj <- st[st$tier == "trajectory", ]
  expect_equal(traj$status, c("computed", "computed", "insufficient_profiles", "insufficient_profiles"))
  expect_true(all(is.na(traj$cutoff[3:4])))
  t <- res$trajectory_outliers
  skipped <- t$stratum_status == "insufficient_profiles"
  expect_equal(sum(skipped), 3L)
  expect_true(all(is.na(t$mahalanobis_distance[skipped])))
  expect_false(any(t$flagged_trajectory[skipped]))

  bias <- st[st$tier == "bias_sensitivity" & st$metric == "auclast", ]
  expect_equal(bias$status, c("computed", "computed", "computed", "insufficient_profiles"))
  expect_true(is.na(bias$cohort_mean[4]))

  printed <- capture.output(print(res))
  expect_true(any(grepl("Not screened", printed)))
})

test_that("a stratum with a non-positive exposure is skipped, not fatal", {
  d <- grouped_sample()
  d$CONC[d$USUBJID == "S08"] <- 0
  expect_error(screen_outliers(d), "strictly positive")
  res <- screen_outliers(d, group_by = "DOSE")
  bias <- res$strata_status[res$strata_status$tier == "bias_sensitivity" &
    res$strata_status$metric == "auclast", ]
  expect_equal(bias$status[bias$stratum == "DOSE=20"], "exposure_not_quantifiable")
  expect_equal(bias$status[bias$stratum == "DOSE=10"], "computed")
})

test_that("group_by validates its columns once per profile", {
  d <- grouped_sample()
  expect_error(screen_outliers(d, group_by = "NOPE"), "not found in data")
  d$VARY <- d$ARM
  d$VARY[d$USUBJID == "S01" & d$ACTUAL_TIME == 0.5] <- "Z"
  expect_error(screen_outliers(d, group_by = "VARY"), "constant within")
  d$MISS <- d$ARM
  d$MISS[d$USUBJID == "S12"] <- NA
  res <- suppressMessages(screen_outliers(d, group_by = "MISS"))
  expect_true("MISS=(missing)" %in% res$strata$stratum)
  expect_equal(res$strata$n_profiles[res$strata$stratum == "MISS=(missing)"], 1L)
  expect_message(screen_outliers(d, group_by = "MISS"), "missing for 1 profile")
})

test_that("composite groups and relabelled columns work", {
  d <- grouped_sample()
  res <- screen_outliers(d, group_by = c("COHORT", "ARM"))
  expect_equal(nrow(res$strata), 4L)
  expect_true("COHORT=1, ARM=A" %in% res$strata$stratum)
  d$G2 <- d$DOSE
  res2 <- screen_outliers(d, group_by = c(Dose = "G2"))
  expect_equal(res2$strata$stratum, c("Dose=10", "Dose=20", "Dose=40"))
})

test_that("the grouped print says what was compared and counts distinct points", {
  res <- screen_outliers(grouped_sample(), group_by = "DOSE")
  printed <- capture.output(print(res))
  expect_true(any(grepl("Compared within DOSE", printed)))
  expect_true(any(grepl("distinct flagged points=", printed)))
  expect_true(any(grepl("rule triggers", printed)))
})
