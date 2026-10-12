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

# opnca-r issue 13 / opnca issue 56: BE must analyse the exposure opnca() reports.
be_sample <- function() {
  utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
}

# Treatment contrast of the per-profile AUClast opnca() reports for the same data and
# options: mean over the RT sequence minus mean over the TR sequence of the
# half-difference in log exposure (the 2x2 crossover estimator).
calculate_contrast <- function(d, ...) {
  d$PID <- paste(d$USUBJID, d$PERIOD, sep = "_P")
  o <- as.data.frame(opnca(d, id = "PID", metrics = "auclast", ...))
  prof <- unique(d[c("PID", "USUBJID", "PERIOD", "TREATMENT")])
  prof$y <- o$value[match(prof$PID, o$profile_id)]
  w <- stats::reshape(
    transform(prof, per = paste0("p", PERIOD))[c("USUBJID", "TREATMENT", "per", "y")],
    idvar = "USUBJID", timevar = "per", direction = "wide"
  )
  w$d <- 0.5 * (log(w$y.p2) - log(w$y.p1))
  m <- tapply(w$d, w$TREATMENT.p1 == "R", mean)
  unname(m["TRUE"] - m["FALSE"])
}

test_that("opnca_bioequivalence auclast equals the opnca() AUClast contrast for every integration rule", {
  d <- be_sample()
  for (rule in c("linear-up-log-down", "linear", "log-down")) {
    be <- as.data.frame(opnca_bioequivalence(
      d, design = "2x2", metrics = "auclast", integration = rule
    ))
    expect_equal(be$log_diff, calculate_contrast(d, integration = rule), tolerance = 1e-10, info = rule)
  }
  # The reproducer from the issue: default now follows opnca()'s linear-up/log-down rule.
  default <- as.data.frame(opnca_bioequivalence(d, design = "2x2", metrics = "auclast"))
  expect_equal(default$gmr, 0.966104, tolerance = 1e-6)
  linear <- as.data.frame(opnca_bioequivalence(d, design = "2x2", metrics = "auclast", integration = "linear"))
  expect_equal(linear$gmr, 0.966567, tolerance = 1e-6)
})

test_that("integration = 'log-down' is a distinct rule from 'linear-up-log-down' (opnca#57)", {
  d <- be_sample()
  gmr <- function(rule, engine = "tensor") {
    as.data.frame(opnca_bioequivalence(
      d, design = "2x2", metrics = "auclast", integration = rule, engine = engine
    ))$gmr
  }
  # Same value the core CLI reports for the shipped be_2x2_sample.csv.
  expect_equal(gmr("log-down"), 0.966055, tolerance = 1e-6)
  expect_equal(gmr("log-down", "reference"), 0.966055, tolerance = 1e-6)
  expect_gt(abs(gmr("log-down") - gmr("linear-up-log-down")), 1e-5)

  # opnca() itself reports the per-profile AUClast, which differs under the pure rule.
  d$PID <- paste(d$USUBJID, d$PERIOD, sep = "_P")
  auclast <- function(rule) {
    as.data.frame(opnca(d, id = "PID", metrics = "auclast", integration = rule))$value
  }
  expect_false(isTRUE(all.equal(auclast("log-down"), auclast("linear-up-log-down"))))
})

test_that("opnca_bioequivalence cmax ignores the integration rule and engines agree", {
  d <- be_sample()
  cmax <- function(rule) {
    as.data.frame(opnca_bioequivalence(d, design = "2x2", metrics = "cmax", integration = rule))$gmr
  }
  expect_equal(cmax("linear"), cmax("linear-up-log-down"))
  for (rule in c("linear", "log-down", "linear-up-log-down")) {
    t <- as.data.frame(opnca_bioequivalence(d, metrics = "auclast", integration = rule, engine = "tensor"))
    r <- as.data.frame(opnca_bioequivalence(d, metrics = "auclast", integration = rule, engine = "reference"))
    expect_equal(t$gmr, r$gmr, tolerance = 1e-9, info = rule)
  }
})

test_that("opnca_bioequivalence applies the BLQ columns and policy like opnca()", {
  d <- be_sample()
  d$LLOQ <- 0.5
  # Flag the last two samples of every period-1 Reference profile as BLQ.
  key <- paste(d$USUBJID, d$PERIOD)
  d$BLQ <- ave(seq_len(nrow(d)), key, FUN = function(i) seq_along(i) > length(i) - 2) == 1 &
    d$PERIOD == 1 & d$TREATMENT == "R"
  ignored <- as.data.frame(opnca_bioequivalence(d, metrics = "auclast"))$gmr
  honoured <- as.data.frame(opnca_bioequivalence(d, metrics = "auclast", lloq = "LLOQ", blq = "BLQ"))
  expect_false(isTRUE(all.equal(ignored, honoured$gmr, tolerance = 1e-6)))
  half <- as.data.frame(opnca_bioequivalence(
    d, metrics = "auclast", lloq = "LLOQ", blq = "BLQ",
    blq_postdose = "half-lloq", blq_terminal = "half-lloq"
  ))
  expect_false(isTRUE(all.equal(honoured$gmr, half$gmr, tolerance = 1e-9)))
  expect_equal(
    honoured$log_diff,
    calculate_contrast(d, lloq = "LLOQ", blq = "BLQ"),
    tolerance = 1e-10
  )
})

test_that("opnca_bioequivalence rejects unsupported metrics and multiple imputation", {
  d <- be_sample()
  expect_error(opnca_bioequivalence(d, metrics = "aucinf_obs"), "auclast or cmax|cmax and auclast")
  expect_error(opnca_bioequivalence(d, missingness = "multiple-imputation"), "should be one of")
})

test_that("opnca_bioequivalence sensitivity follows the integration rule", {
  d <- be_sample()
  for (rule in c("linear", "linear-up-log-down")) {
    fit <- opnca_bioequivalence(d, metrics = "auclast", sensitivity = TRUE, integration = rule)
    expect_true(nrow(fit$sensitivity) > 0)
    expect_true(all(is.finite(fit$sensitivity$d_gmr_d_conc)))
  }
  a <- opnca_bioequivalence(d, metrics = "auclast", sensitivity = TRUE, integration = "linear")$sensitivity
  b <- opnca_bioequivalence(d, metrics = "auclast", sensitivity = TRUE)$sensitivity
  expect_false(isTRUE(all.equal(a$d_gmr_d_conc, b$d_gmr_d_conc)))
})
