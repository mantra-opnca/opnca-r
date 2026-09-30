make_fim_test_data <- function(n_subj = 6) {
  times <- c(0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0)
  rows <- list()
  for (s in seq_len(n_subj)) {
    s_id <- sprintf("SUBJ-%d", s)
    ka <- 1.8 + 0.1 * s
    ke <- 0.15 + 0.01 * s
    v <- 0.9 + 0.05 * s
    dose <- 100.0
    for (t in times) {
      c_val <- if (t == 0.0) 0.0 else (dose / v) * (ka / (ka - ke)) * (exp(-ke * t) - exp(-ka * t))
      rows[[length(rows) + 1]] <- data.frame(
        USUBJID = s_id,
        ACTUAL_TIME = t,
        CONC = max(0.0, c_val),
        DOSE = dose,
        ROUTE = "oral",
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

test_that("opnca_fim identifies base model in profile mode", {
  df <- make_fim_test_data(1)
  res <- opnca_fim(df, mode = "profile", target_model = "1-comp-oral")

  expect_s3_class(res, "opnca_fim")
  expect_equal(res$mode, "profile")
  expect_true(!is.null(res$ranked_candidates))
  expect_true(nrow(res$parameter_estimates) >= 3)
  expect_true("CL_F" %in% res$parameter_estimates$parameter)
  expect_true("V1_F" %in% res$parameter_estimates$parameter)
  expect_true("KA" %in% res$parameter_estimates$parameter)
})

test_that("opnca_fim performs cohort screening and produces syntax blocks", {
  df <- make_fim_test_data(6)
  res <- opnca_fim(df, mode = "cohort", target_model = "1-comp-oral", export_ie = TRUE)

  expect_s3_class(res, "opnca_fim")
  expect_equal(res$mode, "cohort")
  expect_equal(res$subject_count, 6L)
  expect_true(nrow(res$candidate_support) > 0)
  expect_true(nrow(res$cohort_parameters) >= 3)
  expect_true(nrow(res$subject_winners) == 6L)

  # Check syntax blocks
  expect_true(!is.null(res$initial_estimates$nonmem))
  expect_true(grepl("\\$THETA", res$initial_estimates$nonmem))
  expect_true(!is.null(res$initial_estimates$monolix))
  expect_true(grepl("CL_F =", res$initial_estimates$monolix))
  expect_true(!is.null(res$initial_estimates$pumas))
  expect_true(grepl("@init begin", res$initial_estimates$pumas))
  expect_true(!is.null(res$initial_estimates$nlmixr2))
  expect_true(grepl("ini\\(\\{", res$initial_estimates$nlmixr2))
  expect_true(grepl("t_cl_f <-", res$initial_estimates$nlmixr2))
})

test_that("opnca_fim generates robust initial estimates", {
  df <- make_fim_test_data(1)
  res <- opnca_fim(df, mode = "initial_estimates", target_model = "1-comp-oral")

  expect_s3_class(res, "opnca_fim")
  expect_equal(res$mode, "initial_estimates")
  expect_true(res$nca_anchors$cmax > 0)
  expect_true(res$nca_anchors$auc_last > 0)
  expect_true(nrow(res$refined_parameters) >= 3)
  expect_true(grepl("ini\\(\\{", res$nlmixr2_block))
  expect_true(grepl("\\$THETA", res$nonmem_theta_block))
})

test_that("opnca_fim handles input errors gracefully", {
  expect_error(opnca_fim("not_a_data_frame"), "`data` must be a data frame")
  expect_error(opnca_fim(data.frame(), mode = "invalid_mode"))
})

test_that("opnca_fim target_model round-trips reported structures and rejects unknown input", {
  df <- make_fim_test_data(1)
  full <- opnca_fim(df, mode = "profile")
  rk <- full$ranked_candidates
  # Structures whose labels the old keyword parser could not reproduce.
  pick <- unique(c(1L, grep("transit", rk$structure)[1], grep("saturable absorption", rk$structure)[1]))
  for (i in pick[!is.na(pick)]) {
    g <- opnca_fim(df, mode = "profile", target_model = rk$structure[i])
    expect_equal(g$recommended_structure, rk$structure[i])
    expect_equal(g$ranked_candidates$deviance[1], rk$deviance[i], tolerance = 1e-6)
  }
  expect_error(opnca_fim(df, mode = "profile", target_model = "nope"), "does not match")
})

test_that("opnca_fim top_k returns per-candidate curves and parameters", {
  df <- make_fim_test_data(1)
  base <- opnca_fim(df, mode = "profile")
  expect_null(base$fitted_curves)
  expect_null(base$candidate_parameters)

  res <- opnca_fim(df, mode = "profile", top_k = 3L)
  fc <- res$fitted_curves
  expect_named(fc, c("structure", "rank", "time", "concentration"))
  expect_equal(sort(unique(fc$rank)), 1:3)
  expect_equal(nrow(fc), 3L * 201L)
  expect_equal(fc$concentration[fc$rank == 1L], res$fitted_curve$concentration)
  cp <- res$candidate_parameters
  expect_named(cp, c("structure", "rank", "parameter", "estimate", "standard_error", "rse_pct"))
  expect_equal(sort(unique(cp$rank)), 1:3)
  expect_equal(cp$estimate[cp$rank == 1L], res$parameter_estimates$estimate)
  expect_error(opnca_fim(df, mode = "profile", top_k = -1), "non-negative")
})
