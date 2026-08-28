test_that("opnca_bioequivalence recovers a known 2x2 GMR and reports rBA fields", {
  make_period <- function(id, period, treatment, scale) {
    times <- c(0, 1, 2, 4, 8, 12)
    conc <- scale * c(0, 5, 4, 2.5, 1, 0.4)
    data.frame(
      USUBJID = id, ACTUAL_TIME = times, CONC = conc, DOSE = 100,
      ROUTE = "extravascular", PERIOD = period, TREATMENT = treatment,
      stringsAsFactors = FALSE
    )
  }

  rows <- list()
  n <- 1
  for (s in 1:12) {
    subj <- sprintf("s%02d", s)
    subj_scale <- 1 + 0.01 * (s - 6)
    if (s %% 2 == 1) {
      rows[[n]] <- make_period(subj, 1, "R", subj_scale)
      n <- n + 1
      rows[[n]] <- make_period(subj, 2, "T", subj_scale * 1.05)
      n <- n + 1
    } else {
      rows[[n]] <- make_period(subj, 1, "T", subj_scale * 1.05)
      n <- n + 1
      rows[[n]] <- make_period(subj, 2, "R", subj_scale)
      n <- n + 1
    }
  }
  data <- do.call(rbind, rows)

  fit <- opnca_bioequivalence(
    data = data,
    id = "USUBJID",
    period = "PERIOD",
    treatment = "TREATMENT",
    design = "2x2",
    metrics = "auclast"
  )

  expect_s3_class(fit, "opnca_be")
  auc <- fit$summaries[fit$summaries$metric == "auclast", ]
  expect_equal(auc$reference_treatment, "R")
  expect_equal(auc$test_treatment, "T")
  expect_equal(auc$gmr, 1.05, tolerance = 0.01)
  expect_true(auc$is_be_regulatory)
  # rBA fields exist and are self-consistent with the significance threshold.
  expect_equal(auc$is_significantly_different, auc$p_value_difference < auc$rba_alpha)
  expect_true(auc$rba_ci_lower <= auc$gmr && auc$gmr <= auc$rba_ci_upper)
})

test_that("opnca_bioequivalence design_file drives the general crossover ANOVA engine", {
  design_yaml <- tempfile(fileext = ".yaml")
  writeLines(
    c(
      "name: test_partial_replicate",
      "treatments: [R, T]",
      "sequences:",
      "  - name: TRR",
      "    treatments: [T, R, R]",
      "  - name: RTR",
      "    treatments: [R, T, R]",
      "  - name: RRT",
      "    treatments: [R, R, T]"
    ),
    design_yaml
  )

  make_subject <- function(id, treatments, base_offset) {
    times <- c(0, 1, 2, 4, 8)
    rows <- list()
    for (period in seq_along(treatments)) {
      trt <- treatments[period]
      scale <- if (trt == "T") 1.05 else 1.0
      conc <- scale * base_offset * c(0, 5, 4, 2.5, 1)
      rows[[period]] <- data.frame(
        USUBJID = id, ACTUAL_TIME = times, CONC = conc, DOSE = 100,
        ROUTE = "extravascular", PERIOD = period, TREATMENT = trt,
        stringsAsFactors = FALSE
      )
    }
    do.call(rbind, rows)
  }

  sequences <- list(c("T", "R", "R"), c("R", "T", "R"), c("R", "R", "T"))
  subjects <- list()
  n <- 1
  for (seq in sequences) {
    for (rep in 1:4) {
      subjects[[n]] <- make_subject(sprintf("s%02d", n), seq, 1 + 0.02 * n)
      n <- n + 1
    }
  }
  data <- do.call(rbind, subjects)

  fit <- opnca_bioequivalence(
    data = data,
    id = "USUBJID",
    period = "PERIOD",
    treatment = "TREATMENT",
    design_file = design_yaml,
    metrics = "auclast"
  )

  expect_s3_class(fit, "opnca_be")
  expect_equal(nrow(fit$summaries), 1)
  expect_equal(fit$summaries$reference_treatment, "R")
  expect_equal(fit$summaries$test_treatment, "T")
  expect_equal(fit$summaries$gmr, 1.05, tolerance = 0.01)

  # Rejects a data set that doesn't match any declared sequence.
  bad_data <- make_subject("bad1", c("T", "T", "T"), 1.0)
  expect_error(
    opnca_bioequivalence(
      data = bad_data, id = "USUBJID", period = "PERIOD", treatment = "TREATMENT",
      design_file = design_yaml, metrics = "auclast"
    ),
    "matches no declared sequence"
  )

  # joint/bootstrap/sensitivity are rejected for custom designs.
  expect_error(
    opnca_bioequivalence(
      data = data, id = "USUBJID", period = "PERIOD", treatment = "TREATMENT",
      design_file = design_yaml, metrics = "auclast", joint = TRUE
    ),
    "not yet supported for custom designs"
  )
})

deterministic_unit_noise <- function(seed, index) {
  # Deterministic fixed-seed value in [-1, 1] (classic sine-hash trick; avoids R's
  # 32-bit integer overflow, unlike a literal port of the Rust xorshift version).
  x <- sin((seed + index) * 12.9898) * 43758.5453
  frac <- x - floor(x)
  frac * 2 - 1
}

make_period_with_shape_noise <- function(id, period, treatment, scale, seed, profile_index) {
  # A shared-amplitude-only fixture (every period an exact scalar multiple of one
  # curve) makes AUC and Cmax exactly collinear across subjects, which is fine for
  # the marginal TOST/bootstrap/sensitivity checks below but degenerate for the
  # joint AUC-Cmax Hotelling statistic (a real bivariate covariance can't be
  # estimated from perfectly collinear data). Independent per-profile absorption/
  # elimination jitter breaks that exact proportionality, matching the fix applied
  # to the Rust differential test fixture for the same reason.
  times <- c(0, 1, 2, 4, 8, 12)
  ka <- 1.2 + 0.3 * deterministic_unit_noise(seed, profile_index * 2)
  ke <- 0.35 + 0.05 * deterministic_unit_noise(seed, profile_index * 2 + 1)
  conc <- scale * 10 * exp(-ke * times) * (1 - exp(-ka * times))
  data.frame(
    USUBJID = id, ACTUAL_TIME = times, CONC = conc, DOSE = 100,
    ROUTE = "extravascular", PERIOD = period, TREATMENT = treatment,
    stringsAsFactors = FALSE
  )
}

test_that("opnca_bioequivalence joint/bootstrap/sensitivity populate their output structures", {
  rows <- list()
  n <- 1
  for (s in 1:12) {
    subj <- sprintf("s%02d", s)
    subj_scale <- 1 + 0.01 * (s - 6)
    if (s %% 2 == 1) {
      rows[[n]] <- make_period_with_shape_noise(subj, 1, "R", subj_scale, 20260828, 2 * s)
      n <- n + 1
      rows[[n]] <- make_period_with_shape_noise(subj, 2, "T", subj_scale * 1.05, 20260828, 2 * s + 1)
      n <- n + 1
    } else {
      rows[[n]] <- make_period_with_shape_noise(subj, 1, "T", subj_scale * 1.05, 20260828, 2 * s)
      n <- n + 1
      rows[[n]] <- make_period_with_shape_noise(subj, 2, "R", subj_scale, 20260828, 2 * s + 1)
      n <- n + 1
    }
  }
  data <- do.call(rbind, rows)

  fit <- opnca_bioequivalence(
    data = data,
    id = "USUBJID",
    period = "PERIOD",
    treatment = "TREATMENT",
    design = "2x2",
    metrics = c("auclast", "cmax"),
    joint = TRUE,
    bootstrap = TRUE,
    bootstrap_replicates = 200L,
    sensitivity = TRUE
  )

  expect_s3_class(fit, "opnca_be")
  expect_equal(nrow(fit$summaries), 2)

  # `joint$hotelling_f_stat`/`joint$joint_p_value`/`joint$correlation_auc_cmax` are a
  # real bivariate Hotelling T-squared computation (see the fix to
  # crates/opnca-tensor-engine/src/bioequivalence.rs's `evaluate_joint_bioequivalence`,
  # which previously hardcoded `correlation_auc_cmax = 0.65` and `joint_p_value = 0.01`
  # regardless of the input data). Assert real, data-derived properties, not just types.
  expect_false(is.null(fit$joint))
  expect_true(fit$joint$correlation_auc_cmax > 0 && fit$joint$correlation_auc_cmax < 1)
  expect_true(is.finite(fit$joint$hotelling_f_stat) && fit$joint$hotelling_f_stat >= 0)
  expect_true(fit$joint$joint_p_value >= 0 && fit$joint$joint_p_value <= 1)
  expect_type(fit$joint$joint_passed, "logical")

  expect_true(is.data.frame(fit$bootstrap))
  expect_equal(nrow(fit$bootstrap), 2)

  expect_true(is.data.frame(fit$sensitivity))
  expect_true(nrow(fit$sensitivity) > 0)
})
