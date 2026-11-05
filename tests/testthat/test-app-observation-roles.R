# The app's optional observation roles and BLQ rules (opnca-r#29): mapped
# roles reach opnca() unchanged, and an unmapped role changes nothing.
blq_fixture <- function() {
  d <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  d$LLOQ <- 3
  d$BLQ <- d$CONC < 3
  d$NOMINAL_TIME <- round(d$ACTUAL_TIME)
  d$TAU <- 24
  d
}

base_body <- list(
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
  metrics = list("cmax", "auclast", "lambda_z", "half_life", "aucinf_obs")
)
metrics <- c("cmax", "auclast", "lambda_z", "half_life", "aucinf_obs")

values <- function(df) {
  df <- df[df$estimand == "observed_only", ]
  stats_key <- paste(df$profile_id, df$metric)
  structure(df$value, names = stats_key)
}

test_that("mapped LLOQ and BLQ columns give the same parameters as opnca() called directly", {
  d <- blq_fixture()
  stopifnot(any(d$BLQ))
  app <- .opnca_app_run_calculate_full(d, c(base_body, list(lloq = "LLOQ", blq = "BLQ")))$results
  direct <- as.data.frame(opnca(d, lloq = "LLOQ", blq = "BLQ", metrics = metrics))
  expect_equal(values(app), values(direct))
  # And they differ from ignoring the BLQ flag, so the roles were used.
  plain <- as.data.frame(opnca(d, metrics = metrics))
  expect_false(isTRUE(all.equal(values(app), values(plain))))
})

test_that("the BLQ rules, nominal time and a tau column are passed through", {
  d <- blq_fixture()
  body <- c(base_body, list(
    lloq = "LLOQ", blq = "BLQ", nominal_time = "NOMINAL_TIME", tau_column = "TAU",
    blq_predose = "zero", blq_postdose = "half-lloq", blq_terminal = "lloq-over-sqrt2"
  ))
  body$metrics <- c(base_body$metrics, list("auctau"))
  app <- .opnca_app_run_calculate_full(d, body)$results
  direct <- as.data.frame(opnca(
    d, lloq = "LLOQ", blq = "BLQ", nominal_time = "NOMINAL_TIME", tau = "TAU",
    blq_predose = "zero", blq_postdose = "half-lloq", blq_terminal = "lloq-over-sqrt2",
    metrics = c(metrics, "auctau")
  ))
  expect_equal(values(app), values(direct))
})

test_that("with no new roles mapped the results are those of the plain call", {
  d <- blq_fixture()
  app <- .opnca_app_run_calculate_full(d, base_body)$results
  expect_equal(values(app), values(as.data.frame(opnca(d, metrics = metrics))))
  # Blank roles and default rules are the same as leaving them out.
  blank <- .opnca_app_run_calculate_full(d, c(base_body, list(
    lloq = "", blq = "", missing = "", nominal_time = "", infusion_duration = "", tau_column = "",
    blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"
  )))$results
  expect_equal(values(blank), values(app))
})

test_that("an unknown column or BLQ rule is a clear error", {
  d <- blq_fixture()
  expect_error(.opnca_app_run_calculate_full(d, c(base_body, list(lloq = "NOPE"))), "Column\\(s\\) not found.*NOPE")
  expect_error(.opnca_app_run_calculate_full(d, c(base_body, list(tau_column = "NOPE"))), "Column\\(s\\) not found.*NOPE")
  expect_error(.opnca_app_run_calculate_full(d, c(base_body, list(blq_terminal = "drop"))), "blq_terminal")
})

test_that("the terminal-fit route uses the same observation roles", {
  d <- blq_fixture()
  body <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE")
  with_roles <- .opnca_app_terminal_fit(d, c(body, list(lloq = "LLOQ", blq = "BLQ")))
  direct <- as.data.frame(opnca(d, lloq = "LLOQ", blq = "BLQ", metrics = "half_life"))
  direct <- direct[direct$estimand == "observed_only", ]
  for (p in with_roles$profiles) {
    want <- direct$value[direct$profile_id == p$profile_id]
    if (length(want) == 1L && is.finite(want) && !is.null(p$half_life)) {
      expect_equal(p$half_life, want, tolerance = 1e-8, info = p$profile_id)
    }
  }
})

qc_codes <- function(qc) vapply(qc$findings, function(f) f$code, "")

test_that("the data checks inspect the new roles", {
  d <- blq_fixture()
  ok <- .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE",
                      lloq = "LLOQ", blq = "BLQ", nominal_time = "NOMINAL_TIME")
  expect_false(any(c("lloq_not_numeric", "blq_not_logical", "lloq_varies", "blq_above_lloq") %in% qc_codes(ok)))

  bad <- d
  bad$BLQ <- ifelse(bad$BLQ, "Y", "N")
  bad$LLOQ[1] <- "<1"
  bad$NOMINAL_TIME[2] <- "pre-dose"
  qc <- .opnca_app_qc(bad, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE",
                      lloq = "LLOQ", blq = "BLQ", nominal_time = "NOMINAL_TIME")
  codes <- qc_codes(qc)
  expect_true(all(c("blq_not_logical", "lloq_not_numeric", "nominal_time_not_numeric") %in% codes))
  severities <- vapply(qc$findings, function(f) f$severity, "")[match(c("blq_not_logical", "lloq_not_numeric"), codes)]
  expect_identical(severities, c("error", "error"))

  # 0/1 flags are accepted, as opnca() accepts them.
  numeric_flags <- d
  numeric_flags$BLQ <- as.integer(numeric_flags$BLQ)
  expect_false("blq_not_logical" %in% qc_codes(.opnca_app_qc(numeric_flags, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", blq = "BLQ")))

  odd <- d
  odd$LLOQ[odd$USUBJID == odd$USUBJID[1]][1] <- 0.5
  odd$BLQ[which(odd$CONC > 3)[1]] <- TRUE
  codes <- qc_codes(.opnca_app_qc(odd, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", lloq = "LLOQ", blq = "BLQ"))
  expect_true(all(c("lloq_varies", "blq_above_lloq") %in% codes))
})

test_that("a preset mapping carries the new roles to /api/v1/meta", {
  path <- tempfile(fileext = ".csv")
  utils::write.csv(blq_fixture(), path, row.names = FALSE)
  session <- .opnca_serve_prepare(path, port = 4242L, mapping = list(
    lloq = "LLOQ", blq = "BLQ", tau = "TAU", blq_postdose = "zero"
  ))
  request <- list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL)
  preset <- .opnca_route_meta(request, session$port, session$dataset_env)$data$config$preset_mapping
  expect_identical(preset[c("lloq", "blq", "tau", "blq_postdose")], list(lloq = "LLOQ", blq = "BLQ", tau = "TAU", blq_postdose = "zero"))
})
