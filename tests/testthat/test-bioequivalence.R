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

test_that("opnca_bioequivalence joint/bootstrap/sensitivity populate their output structures", {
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
    metrics = c("auclast", "cmax"),
    joint = TRUE,
    bootstrap = TRUE,
    bootstrap_replicates = 200L,
    sensitivity = TRUE
  )

  expect_s3_class(fit, "opnca_be")
  expect_equal(nrow(fit$summaries), 2)

  # NOTE: `joint$hotelling_f_stat`/`joint$joint_p_value` are not yet a real bivariate
  # Hotelling T-squared computation (crates/opnca-tensor-engine/src/bioequivalence.rs's
  # `evaluate_joint_bioequivalence` currently hardcodes `correlation_auc_cmax = 0.65`
  # and `joint_p_value = 0.01` regardless of the input data). This test therefore only
  # checks the output structure, not the numeric values, so it does not silently
  # assert that a fabricated statistic is a correct one. See CLAUDE.md.
  expect_false(is.null(fit$joint))
  expect_true(is.numeric(fit$joint$hotelling_f_stat))
  expect_true(is.numeric(fit$joint$joint_p_value))
  expect_type(fit$joint$joint_passed, "logical")

  expect_true(is.data.frame(fit$bootstrap))
  expect_equal(nrow(fit$bootstrap), 2)

  expect_true(is.data.frame(fit$sensitivity))
  expect_true(nrow(fit$sensitivity) > 0)
})
