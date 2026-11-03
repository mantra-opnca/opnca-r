# The app's grouping columns (opnca-r#21): calculate results and summary, the
# data checks, and the calculate route.

grouped_app_data <- function() {
  read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}

app_request <- function(query = list()) {
  list(get_header = function(name) list(Host = "127.0.0.1:4242")[[name]], query = query)
}

app_env <- function(data) {
  env <- new.env(parent = emptyenv())
  env$data <- data
  env
}

test_that("calculate returns grouping columns after profile_id and the package's grouped summary", {
  d <- grouped_app_data()
  full <- .opnca_app_run_calculate_full(d, list(group_by = list("COHORT", "ARM"), metrics = list("cmax", "auclast")))
  expect_identical(names(full$results), c("profile_id", "COHORT", "ARM", "metric", "estimand", "value", "unit", "status"))
  expect_identical(full$group_by, c("COHORT", "ARM"))
  # The summary is summary.opnca_fit() on the same call, as a plain data frame.
  fit <- opnca(d, group_by = c("COHORT", "ARM"), metrics = c("cmax", "auclast"))
  expect_equal(full$summary, as.data.frame(structure(summary(fit), class = "data.frame")))
  expect_identical(names(full$summary)[1:3], c("COHORT", "ARM", "metric"))
  expect_equal(sum(full$summary$n_profiles[full$summary$metric == "cmax"]), 12L)

  # The compatibility helper keeps its shape, plus the grouping columns.
  expect_identical(names(.opnca_app_run_calculate(d, list(metrics = list("cmax")))),
                   c("profile_id", "metric", "estimand", "value", "unit", "status"))
  plain <- .opnca_app_run_calculate_full(d, list(metrics = list("cmax")))
  expect_identical(plain$group_by, character(0))
  expect_equal(plain$summary$n_profiles, 12L)
})

test_that("calculate rejects an unknown grouping column and a value that varies within a profile", {
  d <- grouped_app_data()
  expect_error(.opnca_app_run_calculate_full(d, list(group_by = list("SITE"))), "Column\\(s\\) not found")
  d$ARM[2] <- "B"
  expect_error(.opnca_app_run_calculate_full(d, list(group_by = list("ARM"))), "not constant within profile")
})

test_that("the calculate route returns results, summary and the grouping columns", {
  response <- new.env(parent = emptyenv())
  result <- .opnca_route_analysis_calculate(
    app_request(), response, list(group_by = list("DOSE"), metrics = list("cmax")), 4242L, app_env(grouped_app_data())
  )
  expect_true(result$ok)
  expect_identical(as.character(result$data$group_by), "DOSE")
  expect_identical(result$data$summary$DOSE, c("10", "20", "40"))
  expect_identical(result$data$summary$n_profiles, c(6L, 3L, 3L))
  expect_true("DOSE" %in% names(result$data$results))

  response2 <- new.env(parent = emptyenv())
  bad <- .opnca_route_analysis_calculate(
    app_request(), response2, list(group_by = list("NOPE")), 4242L, app_env(grouped_app_data())
  )
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)
})

test_that("data checks flag a grouping value that varies within a profile and missing values", {
  d <- grouped_app_data()
  d$ARM[2] <- "B"
  d$COHORT[d$USUBJID == "S12"] <- NA
  d$DOSE_TEXT <- ifelse(d$DOSE == 10, "10.0", as.character(d$DOSE))
  d$DOSE_TEXT[1] <- "10"
  qc <- .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = c("ARM", "COHORT", "DOSE_TEXT"))
  hit <- function(code) Filter(function(f) identical(f$code, code), qc$findings)
  inconsistent <- hit("group_inconsistent")
  expect_length(inconsistent, 1L)
  expect_identical(inconsistent[[1]]$severity, "error")
  expect_identical(inconsistent[[1]]$profiles, "S01")
  missing <- hit("group_missing")
  expect_length(missing, 1L)
  expect_identical(missing[[1]]$severity, "warning")
  expect_identical(missing[[1]]$profiles, "S12")

  # "10" and "10.0" are one value, as in opnca(group_by = ).
  ok <- .opnca_app_qc(grouped_app_data(), "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = "COHORT")
  expect_false(any(grepl("^group_", vapply(ok$findings, function(f) f$code, character(1)))))

  d2 <- grouped_app_data()
  d2$metric <- d2$ARM
  bad <- .opnca_app_qc(d2, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = "metric")
  expect_true(any(vapply(bad$findings, function(f) identical(f$code, "group_invalid"), logical(1))))
})

test_that("the data-check route reads comma-separated grouping columns", {
  response <- new.env(parent = emptyenv())
  d <- grouped_app_data()
  d$ARM[2] <- "B"
  result <- .opnca_route_dataset_qc(app_request(list(group_by = "COHORT,ARM")), response, 4242L, app_env(d))
  expect_true(result$ok)
  codes <- vapply(result$data$findings, function(f) f$code, character(1))
  expect_true("group_inconsistent" %in% codes)

  response2 <- new.env(parent = emptyenv())
  bad <- .opnca_route_dataset_qc(app_request(list(group_by = "COHORT,SITE")), response2, 4242L, app_env(d))
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)
})
