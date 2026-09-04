test_that("opnca_cqt recovers a known slope and ICH E14 decision", {
  set.seed(1)
  n_per_subject <- 4
  subjects <- paste0("s", 1:6)
  df <- do.call(rbind, lapply(subjects, function(s) {
    conc <- c(0, 40, 90, 150)
    true_dqtc <- 1.0 + 0.08 * conc
    data.frame(
      SUBJECT_ID = s,
      CONCENTRATION = conc,
      DELTA_QTC = true_dqtc + rnorm(n_per_subject, sd = 0.3),
      TIME = c(0, 1, 2, 4)
    )
  }))

  fit <- opnca_cqt(df, therapeutic_cmax = 100, supratherapeutic_cmax = 200)

  expect_s3_class(fit, "opnca_cqt")
  expect_equal(fit$slope, 0.08, tolerance = 0.02)
  expect_true(fit$n_observations == nrow(df))
  expect_true(fit$n_subjects == length(subjects))
  expect_true(is.data.frame(fit$fixed_effects))
  expect_true("concentration" %in% fit$fixed_effects$name)
  # A fitted line near intercept=1, slope=0.08 predicts ~9ms at Cmax=100 -- well
  # under the 10ms ICH E14 threshold.
  expect_true(fit$therapeutic_ich_e14_negative)
})

test_that("opnca_cqt joint mode surfaces the treatment_active coefficient", {
  df <- data.frame(
    SUBJECT_ID = rep(c("s1", "s2"), each = 4),
    TREATMENT_ACTIVE = rep(c(TRUE, TRUE, FALSE, FALSE), 2),
    CONCENTRATION = rep(c(0, 50, 0, 0), 2),
    DELTA_QTC = c(1.0, 6.5, 0.9, 1.1, 1.2, 7.8, 1.0, 0.8),
    TIME = rep(c(0, 1, 0, 1), 2)
  )
  fit <- opnca_cqt(df, mode = "joint", therapeutic_cmax = 100)
  expect_s3_class(fit, "opnca_cqt")
  expect_true("treatment_active" %in% fit$fixed_effects$name)
})

test_that("opnca_cqt placebo_pair mode subtracts active minus placebo before fitting", {
  df <- data.frame(
    SUBJECT_ID = rep(c("s1", "s2", "s3"), each = 3),
    CONCENTRATION = rep(c(0, 50, 100), 3),
    ACTIVE_DELTA_QTC = rep(c(1.0, 5.0, 9.0), 3),
    PLACEBO_DELTA_QTC = rep(c(0.5, 0.6, 0.4), 3),
    TIME = rep(c(0, 1, 2), 3)
  )
  fit <- opnca_cqt(df, mode = "placebo_pair", therapeutic_cmax = 50)
  expect_s3_class(fit, "opnca_cqt")
  # delta_delta_qtc = active - placebo at conc 0/50/100 is (0.5, 4.4, 8.6). The
  # exact OLS slope (Sxy/Sxx = 405/5000, hand-verified) is 0.081, not the
  # previously-hardcoded 0.086 this assertion used to check for.
  expect_equal(fit$slope, 0.081, tolerance = 0.01)
})

test_that("opnca_dose_proportionality recovers strict proportionality and matches the CLI's known fixture", {
  dp <- data.frame(
    SUBJECT_ID = c("s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8", "s9", "s10", "s11", "s12"),
    DOSE = c(5, 5, 5, 10, 10, 10, 25, 25, 25, 50, 50, 50),
    METRIC_VALUE = c(74.9, 76.8, 75.5, 150.2, 148.9, 151.3, 373.1, 376.4, 374.8, 748.2, 751.6, 749.9)
  )
  fit <- opnca_dose_proportionality(dp)

  expect_s3_class(fit, "opnca_dose_proportionality")
  expect_equal(fit$beta_slope, 0.9961, tolerance = 1e-3)
  expect_true(fit$strict_is_dose_proportional)
  expect_true(fit$liberal_is_dose_proportional)
  expect_equal(fit$strict_classification, "StrictlyProportional")
  expect_true(is.data.frame(fit$cohorts))
  expect_equal(nrow(fit$cohorts), 4)
  expect_true(fit$lack_of_fit_adequate_fit)
})

test_that("opnca_dose_proportionality detects a genuinely sub-proportional cohort", {
  doses <- rep(c(5, 10, 25, 50, 100), each = 4)
  true_beta <- 0.70
  metric <- 15 * doses^true_beta * (1 + 0.02 * rep(c(-1, 1, -0.5, 0.5), 5))
  dp <- data.frame(SUBJECT_ID = paste0("s", seq_along(doses)), DOSE = doses, METRIC_VALUE = metric)
  fit <- opnca_dose_proportionality(dp)
  expect_equal(fit$beta_slope, true_beta, tolerance = 0.05)
  expect_false(fit$strict_is_dose_proportional)
})

test_that("opnca_metabolite ratio mode computes MW-adjusted MPR and MIST screening", {
  mb <- data.frame(
    SUBJECT_ID = c("s1", "s2", "s3", "s4"),
    PARENT_AUC = c(168.9, 155.2, 180.5, 162.3),
    METABOLITE_AUC = c(46.0, 42.1, 49.8, 44.5),
    PARENT_CMAX = c(22.5, 20.8, 24.1, 21.9),
    METABOLITE_CMAX = c(6.1, 5.6, 6.7, 5.9),
    PARENT_MW = 300, METABOLITE_MW = 316, PARENT_DOSE = 500
  )
  fit <- opnca_metabolite(mb, mode = "ratio")

  expect_s3_class(fit, "opnca_metabolite")
  # MPR = (metabolite_auc / parent_auc) * (parent_mw / metabolite_mw); hand-check
  # the first pair: (46/168.9) * (300/316) = 0.2585...
  expect_equal(fit$geometric_mean_mpr_auc, 0.2596, tolerance = 5e-3)
  expect_false(is.na(fit$apparent_formation_clearance))
  expect_true(is.data.frame(fit$per_subject_mist))
  expect_equal(nrow(fit$per_subject_mist), 4)
  expect_true(fit$cohort_mist_is_disproportionate)
  df <- as.data.frame(fit)
  expect_true(is.data.frame(df))
})

test_that("opnca_metabolite kinetics mode distinguishes elimination- vs formation-rate-limited", {
  kin <- data.frame(
    SUBJECT_ID = c("s1", "s2"),
    LAMBDA_Z_PARENT = c(0.20, 0.20),
    LAMBDA_Z_METABOLITE = c(0.05, 0.195)
  )
  fit <- opnca_metabolite(kin, mode = "kinetics")
  expect_equal(fit$classification[1], "EliminationRateLimited")
  expect_equal(fit$classification[2], "FormationRateLimited")
})

test_that("opnca_metabolite unbound_linear mode propagates fu measurement uncertainty when given", {
  ub <- data.frame(
    SUBJECT_ID = c("s1", "s2"),
    TOTAL_AUC = c(200, 210),
    TOTAL_CMAX = c(20, 21),
    FU = c(0.05, 0.05),
    FU_CV_PERCENT = c(10, 10),
    FU_N_REPLICATES = c(6, 6)
  )
  fit <- opnca_metabolite(ub, mode = "unbound_linear")
  expect_equal(fit$unbound_auc, c(10.0, 10.5), tolerance = 1e-6)
  expect_false(any(is.na(fit$unbound_auc_ci_lower)))
  expect_true(all(fit$unbound_auc_ci_lower < fit$unbound_auc))
  expect_true(all(fit$unbound_auc_ci_upper > fit$unbound_auc))
})

test_that("opnca_metabolite unbound_saturable mode reveals saturation bias vs a linear approximation", {
  sat <- data.frame(
    SUBJECT_ID = "s1",
    TIME = c(0, 1, 2, 4, 8, 12),
    TOTAL_CONCENTRATION = c(0, 80, 60, 30, 10, 2)
  )
  fit <- opnca_metabolite(sat, mode = "unbound_saturable", kd = 5, bmax = 50)
  expect_true(fit$unbound_auc_last > fit$linear_approx_auc)
  expect_true(fit$saturation_bias_pct > 20)

  fit_ci <- opnca_metabolite(
    sat,
    mode = "unbound_saturable", kd = 5, bmax = 50,
    kd_cv_percent = 10, bmax_cv_percent = 10
  )
  expect_false(is.na(fit_ci$auc_u_ci_lower))
  expect_true(fit_ci$auc_u_ci_lower < fit_ci$unbound_auc_last)
  expect_true(fit_ci$auc_u_ci_upper > fit_ci$unbound_auc_last)
})
