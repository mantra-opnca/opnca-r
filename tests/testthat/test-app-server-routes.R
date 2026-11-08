# Direct, in-process tests of the route logic extracted in R/app-server.R.
# These exist specifically because opnca_app() runs its plumber2 API in a
# separate OS process (see R/app-serve.R) that covr cannot instrument -
# calling these functions directly, in the same process the test suite
# runs in, is what actually gets this logic real coverage. The full-stack
# HTTP tests in test-app-server.R remain the ones that prove the real
# wiring (serializer, plumber2 dispatch, actual sockets) works end to end.
#
# plumber2/reqres are opnca_app()'s Suggests-only, opt-in dependencies - skip
# cleanly rather than error on a check environment that doesn't have them.
testthat::skip_if_not_installed("plumber2")
testthat::skip_if_not_installed("reqres")

fake_request <- function(headers = list(), query = list()) {
  list(get_header = function(name) headers[[name]], query = query)
}

fake_response <- function() {
  new.env(parent = emptyenv())
}

PORT <- 4242L
valid_host <- function(extra = list()) {
  utils::modifyList(list(Host = paste0("127.0.0.1:", PORT)), extra)
}

test_that("every route rejects a bad Host header before anything else", {
  bad_host_req <- fake_request(headers = list(Host = "evil.example.com"))
  expect_error(.opnca_route_health(bad_host_req, PORT), class = "reqres_problem")
  expect_error(.opnca_route_meta(bad_host_req, PORT, new.env()), class = "reqres_problem")
})

test_that(".opnca_route_health responds ok with a valid Host", {
  result <- .opnca_route_health(fake_request(headers = valid_host()), PORT)
  expect_true(result$ok)
  expect_identical(result$data$status, "ok")
})

test_that(".opnca_route_meta reports the loaded dataset", {
  env <- new.env(parent = emptyenv())
  env$data <- data.frame(a = 1:3)
  env$source_label <- "demo: x.csv"
  result <- .opnca_route_meta(fake_request(headers = valid_host()), PORT, env)
  expect_true(result$data$loaded)
  expect_identical(result$data$n_rows, 3L)
})

test_that(".opnca_route_datasets_demo_list lists the bundled demos", {
  result <- .opnca_route_datasets_demo_list(fake_request(headers = valid_host()), PORT)
  expect_true("theoph_sample.csv" %in% result$data$datasets$name)
})

test_that(".opnca_route_datasets_demo_load replaces the dataset, or 404s for an unknown name", {
  env <- new.env(parent = emptyenv())
  response <- fake_response()
  result <- .opnca_route_datasets_demo_load(
    fake_request(headers = valid_host()), response, "theoph_sample.csv", PORT, env
  )
  expect_true(result$ok)
  expect_true(is.data.frame(env$data))
  expect_identical(env$source_label, "demo: theoph_sample.csv")

  response2 <- fake_response()
  result2 <- .opnca_route_datasets_demo_load(
    fake_request(headers = valid_host()), response2, "nope.csv", PORT, env
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 404L)
  expect_identical(result2$error$code, "UNKNOWN_DATASET")
})

test_that(".opnca_route_datasets_upload parses a valid CSV and rejects an invalid one", {
  env <- new.env(parent = emptyenv())
  response <- fake_response()
  result <- .opnca_route_datasets_upload(
    fake_request(headers = valid_host()), response, "a,b\n1,2\n", PORT, env
  )
  expect_true(result$ok)
  expect_equal(nrow(env$data), 1L)
  expect_identical(env$source_label, "uploaded file")

  response2 <- fake_response()
  result2 <- .opnca_route_datasets_upload(
    fake_request(headers = valid_host()), response2, "", PORT, env
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)
  expect_identical(result2$error$code, "INVALID_CSV")
})

test_that(".opnca_route_datasets_upload rejects a body over the size cap without parsing it", {
  env <- new.env(parent = emptyenv())
  response <- fake_response()
  oversized_length <- as.character(.opnca_app_max_upload_bytes() + 1)
  result <- .opnca_route_datasets_upload(
    fake_request(headers = valid_host(list(`Content-Length` = oversized_length))),
    response, "irrelevant", PORT, env
  )
  expect_false(result$ok)
  expect_identical(response$status, 413L)
  expect_identical(result$error$code, "UPLOAD_TOO_LARGE")
})

test_that(".opnca_route_dataset_schema 404s with no dataset, and reports schema once loaded", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  response <- fake_response()
  result <- .opnca_route_dataset_schema(fake_request(headers = valid_host()), response, PORT, empty_env)
  expect_false(result$ok)
  expect_identical(response$status, 404L)
  expect_identical(result$error$code, "NO_DATASET")

  loaded_env <- new.env(parent = emptyenv())
  loaded_env$data <- data.frame(USUBJID = "S1", ACTUAL_TIME = 0)
  result2 <- .opnca_route_dataset_schema(fake_request(headers = valid_host()), fake_response(), PORT, loaded_env)
  expect_true(result2$ok)
  expect_identical(as.character(result2$data$columns), c("USUBJID", "ACTUAL_TIME"))
})

test_that(".opnca_route_dataset_preview 404s with no dataset, and returns the load payload once loaded", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  response <- fake_response()
  result <- .opnca_route_dataset_preview(fake_request(headers = valid_host()), response, PORT, empty_env)
  expect_false(result$ok)
  expect_identical(response$status, 404L)

  loaded_env <- new.env(parent = emptyenv())
  loaded_env$data <- .opnca_app_load_demo_dataset("theoph_sample.csv")
  loaded_env$source_label <- "demo: theoph_sample.csv"
  result2 <- .opnca_route_dataset_preview(fake_request(headers = valid_host()), fake_response(), PORT, loaded_env)
  expect_true(result2$ok)
  expect_identical(result2$data$source_label, "demo: theoph_sample.csv")
  expect_true(all(c("report", "schema", "preview") %in% names(result2$data)))
})

test_that(".opnca_route_analysis_terminal 404s with no dataset, 400s on a bad column, and returns profiles", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  response <- fake_response()
  result <- .opnca_route_analysis_terminal(fake_request(headers = valid_host()), response, list(), PORT, empty_env)
  expect_false(result$ok)
  expect_identical(response$status, 404L)

  loaded_env <- new.env(parent = emptyenv())
  loaded_env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  response2 <- fake_response()
  bad <- .opnca_route_analysis_terminal(fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, loaded_env)
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)
  expect_identical(bad$error$code, "TERMINAL_FAILED")

  good <- .opnca_route_analysis_terminal(
    fake_request(headers = valid_host()), fake_response(), list(profile_id = "cohort-01"), PORT, loaded_env
  )
  expect_true(good$ok)
  expect_identical(good$data$profiles[[1]]$profile_id, "cohort-01")
})

test_that(".opnca_route_dataset_qc 404s with no dataset, 400s on unknown columns, and returns findings", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  response <- fake_response()
  result <- .opnca_route_dataset_qc(fake_request(headers = valid_host()), response, PORT, empty_env)
  expect_false(result$ok)
  expect_identical(response$status, 404L)

  loaded_env <- new.env(parent = emptyenv())
  loaded_env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  response2 <- fake_response()
  bad <- .opnca_route_dataset_qc(fake_request(headers = valid_host(), query = list(id = "NOPE")), response2, PORT, loaded_env)
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)

  good <- .opnca_route_dataset_qc(
    fake_request(
      headers = valid_host(),
      query = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE")
    ),
    fake_response(), PORT, loaded_env
  )
  expect_true(good$ok)
  expect_true(all(c("summary", "findings") %in% names(good$data)))
})

test_that("exclusions record their source, can be restored, and are listed", {
  env <- new.env(parent = emptyenv())
  env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  req <- fake_request(headers = valid_host())
  post <- function(body) .opnca_route_dataset_exclude(req, fake_response(), body, PORT, env)

  first <- post(list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = list("cohort-01"), point_times = list(4), source = "manual"))
  expect_true(first$ok)
  expect_identical(first$data$excluded_count, 1L)
  expect_identical(first$data$by_source$manual, 1L)

  second <- post(list(id = "USUBJID", profiles = list("cohort-02"), source = "rule: tier 2"))
  expect_identical(second$data$by_source[["rule: tier 2"]], sum(env$data$USUBJID == "cohort-02"))

  listing <- .opnca_route_dataset_exclusions(
    fake_request(headers = valid_host(), query = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC")),
    fake_response(), PORT, env
  )
  expect_true(listing$ok)
  expect_identical(nrow(listing$data$rows), listing$data$excluded_count)
  expect_true("manual" %in% listing$data$rows$source)

  restored <- post(list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = list("cohort-01"), point_times = list(4), value = FALSE))
  expect_null(restored$data$by_source$manual)
  expect_identical(restored$data$excluded_count, sum(env$data$USUBJID == "cohort-02"))

  cleared <- post(list(clear = TRUE))
  expect_identical(cleared$data$excluded_count, 0L)
  expect_null(env$data$OPNCA_EXCLUDED)
  expect_null(env$data$OPNCA_EXCLUDED_BY)
})

test_that("excluding a point by a non-numeric time column is a clear 400, not a server error", {
  env <- new.env(parent = emptyenv())
  env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  response <- fake_response()
  result <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), response,
    list(id = "USUBJID", time = "ROUTE", point_ids = list("cohort-01"), point_times = list(4)), PORT, env
  )
  expect_false(result$ok)
  expect_identical(response$status, 400L)
  expect_identical(result$error$code, "TIME_NOT_NUMERIC")
  expect_null(env$data$OPNCA_EXCLUDED)
})

test_that("profile records carry the exclusion flag when asked", {
  d <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  d$OPNCA_EXCLUDED <- seq_len(nrow(d)) == 3
  rec <- .opnca_app_profile_records(d, "USUBJID", "ACTUAL_TIME", "CONC", excluded_col = "OPNCA_EXCLUDED")
  expect_identical(sum(rec$excluded), 1L)
  expect_null(.opnca_app_profile_records(d, "USUBJID", "ACTUAL_TIME", "CONC")$excluded)
})

profile_env <- function() {
  env <- new.env(parent = emptyenv())
  env$data <- data.frame(
    USUBJID = c("S1", "S1"), ACTUAL_TIME = c(0, 1), CONC = c(0, 5), DOSE = c(100, 100), ROUTE = c("oral", "oral"),
    stringsAsFactors = FALSE
  )
  env
}

empty_dataset_env <- function() {
  env <- new.env(parent = emptyenv())
  env$data <- NULL
  env
}

test_that("every analysis/profiles route 404s with NO_DATASET when no dataset is loaded", {
  response1 <- fake_response()
  result1 <- .opnca_route_dataset_profiles(fake_request(headers = valid_host()), response1, PORT, empty_dataset_env())
  expect_false(result1$ok)
  expect_identical(response1$status, 404L)
  expect_identical(result1$error$code, "NO_DATASET")

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_calculate(fake_request(headers = valid_host()), response2, list(), PORT, empty_dataset_env())
  expect_false(result2$ok)
  expect_identical(response2$status, 404L)
  expect_identical(result2$error$code, "NO_DATASET")

  response3 <- fake_response()
  result3 <- .opnca_route_analysis_morphometry(fake_request(headers = valid_host()), response3, list(), PORT, empty_dataset_env())
  expect_false(result3$ok)
  expect_identical(response3$status, 404L)
  expect_identical(result3$error$code, "NO_DATASET")

  response4 <- fake_response()
  result4 <- .opnca_route_analysis_fim(fake_request(headers = valid_host()), response4, list(), PORT, empty_dataset_env())
  expect_false(result4$ok)
  expect_identical(response4$status, 404L)
  expect_identical(result4$error$code, "NO_DATASET")

  response5 <- fake_response()
  result5 <- .opnca_route_analysis_outliers(fake_request(headers = valid_host()), response5, list(), PORT, empty_dataset_env())
  expect_false(result5$ok)
  expect_identical(response5$status, 404L)
  expect_identical(result5$error$code, "NO_DATASET")
})

test_that(".opnca_build_api constructs a real plumber2 api object without binding a socket", {
  api <- .opnca_build_api(profile_env(), PORT)
  expect_true(inherits(api, "Plumber2") || is.list(api) || is.environment(api))
})

test_that(".opnca_route_dataset_profiles returns tidy records with default column names", {
  result <- .opnca_route_dataset_profiles(fake_request(headers = valid_host()), fake_response(), PORT, profile_env())
  expect_true(result$ok)
  expect_equal(nrow(result$data$profiles), 2L)
})

test_that(".opnca_route_dataset_exclude handles a real JSON-round-tripped body, not just a plain R list", {
  # A hand-built R list of point_ids/point_times (as every other test in
  # this file uses) can't catch a real class of bug: reqres/jsonlite's
  # default JSON body parsing auto-simplifies a JSON *array of same-shaped
  # objects* into a data.frame rather than a list of named lists. An
  # earlier version of this route took a `points = [{id, time}, ...]`
  # shape and worked fine against a hand-built list in every unit test,
  # but 500'd the first time it was driven from a real browser - this test
  # round-trips through jsonlite::toJSON()/fromJSON() the same way a real
  # HTTP request body does, specifically to catch that class of bug again
  # if it recurs. The route's actual wire shape (parallel point_ids/
  # point_times vectors) was chosen specifically to sidestep it.
  env <- profile_env()
  json <- jsonlite::toJSON(
    list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = c("S1", "S1"), point_times = c(0, 1)),
    auto_unbox = TRUE
  )
  parsed_body <- jsonlite::fromJSON(json, simplifyVector = TRUE)

  result <- .opnca_route_dataset_exclude(fake_request(headers = valid_host()), fake_response(), parsed_body, PORT, env)
  expect_true(result$ok)
  expect_identical(result$data$excluded_count, 2L)
})

test_that(".opnca_route_dataset_exclude marks matching points/profiles, is additive, and clears cleanly", {
  env <- profile_env()
  env$data <- rbind(env$data, data.frame(
    USUBJID = c("S2", "S2"), ACTUAL_TIME = c(0, 1), CONC = c(0, 6), DOSE = c(100, 100), ROUTE = c("oral", "oral"),
    stringsAsFactors = FALSE
  ))

  result1 <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), fake_response(),
    list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S1", point_times = 1),
    PORT, env
  )
  expect_true(result1$ok)
  expect_identical(result1$data$column, "OPNCA_EXCLUDED")
  expect_identical(result1$data$excluded_count, 1L)
  expect_true("OPNCA_EXCLUDED" %in% names(env$data))
  expect_identical(env$data$OPNCA_EXCLUDED, c(FALSE, TRUE, FALSE, FALSE))

  # Additive: applying a whole-profile exclusion afterward keeps the
  # earlier point-level mark rather than resetting the column.
  result2 <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), fake_response(),
    list(id = "USUBJID", profiles = list("S2")),
    PORT, env
  )
  expect_true(result2$ok)
  expect_identical(result2$data$excluded_count, 3L)
  expect_identical(env$data$OPNCA_EXCLUDED, c(FALSE, TRUE, TRUE, TRUE))

  result3 <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), fake_response(), list(clear = TRUE), PORT, env
  )
  expect_true(result3$ok)
  expect_false("OPNCA_EXCLUDED" %in% names(env$data))
})

test_that(".opnca_route_dataset_exclude 404s with no dataset and 400s on an unknown column", {
  response1 <- fake_response()
  result1 <- .opnca_route_dataset_exclude(fake_request(headers = valid_host()), response1, list(), PORT, empty_dataset_env())
  expect_false(result1$ok)
  expect_identical(response1$status, 404L)
  expect_identical(result1$error$code, "NO_DATASET")

  response2 <- fake_response()
  result2 <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, profile_env()
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)
  expect_identical(result2$error$code, "UNKNOWN_COLUMN")
})

test_that(".opnca_route_dataset_profiles 400s on an unknown column", {
  response <- fake_response()
  result <- .opnca_route_dataset_profiles(
    fake_request(headers = valid_host(), query = list(id = "NOPE")), response, PORT, profile_env()
  )
  expect_false(result$ok)
  expect_identical(response$status, 400L)
  expect_identical(result$error$code, "UNKNOWN_COLUMN")
})

test_that(".opnca_route_analysis_calculate runs opnca() and reports a bad column as 400", {
  response <- fake_response()
  result <- .opnca_route_analysis_calculate(
    fake_request(headers = valid_host()), response, list(metrics = list("cmax")), PORT, profile_env()
  )
  expect_true(result$ok)
  expect_identical(result$data$results$metric, "cmax")

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_calculate(
    fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, profile_env()
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)
  expect_identical(result2$error$code, "CALCULATION_FAILED")
})

test_that(".opnca_route_analysis_morphometry runs opnca_morphometry(), reports a bad column, and surfaces an engine failure", {
  cohort <- new.env(parent = emptyenv())
  cohort$data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6)),
    ACTUAL_TIME = rep(c(0, 1, 2, 4, 8, 12), 2),
    CONC = c(0, 10.2, 8.5, 4.2, 1.8, 0.7, 0, 12.1, 9.8, 5.1, 2.2, 0.9),
    DOSE = rep(100, 12), ROUTE = rep("extravascular", 12), stringsAsFactors = FALSE
  )

  response <- fake_response()
  result <- .opnca_route_analysis_morphometry(
    fake_request(headers = valid_host()), response, list(mcmc_draws = 5, dense_points = 5), PORT, cohort
  )
  expect_true(result$ok)
  expect_true(nrow(result$data$exposures) > 0)

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_morphometry(
    fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, cohort
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)

  testthat::local_mocked_bindings(opnca_morphometry = function(...) stop("engine exploded"))
  response3 <- fake_response()
  result3 <- .opnca_route_analysis_morphometry(fake_request(headers = valid_host()), response3, list(), PORT, cohort)
  expect_false(result3$ok)
  expect_identical(response3$status, 422L)
  expect_identical(result3$error$code, "ANALYSIS_FAILED")
})

test_that(".opnca_route_analysis_fim runs opnca_fim(), reports a bad column, and surfaces an engine failure", {
  cohort <- new.env(parent = emptyenv())
  cohort$data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6)),
    ACTUAL_TIME = rep(c(0, 0.5, 1, 2, 4, 8), 2),
    CONC = c(0, 8.9, 6.6, 4.1, 1.6, 0.4, 0, 9.5, 7.1, 4.6, 1.9, 0.5),
    DOSE = rep(100, 12), ROUTE = rep("oral", 12), stringsAsFactors = FALSE
  )

  response <- fake_response()
  result <- .opnca_route_analysis_fim(fake_request(headers = valid_host()), response, list(mode = "cohort"), PORT, cohort)
  expect_true(result$ok)
  expect_identical(result$data$mode, "cohort")

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_fim(fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, cohort)
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)

  testthat::local_mocked_bindings(opnca_fim = function(...) stop("engine exploded"))
  response3 <- fake_response()
  result3 <- .opnca_route_analysis_fim(fake_request(headers = valid_host()), response3, list(), PORT, cohort)
  expect_false(result3$ok)
  expect_identical(response3$status, 422L)
  expect_identical(result3$error$code, "ANALYSIS_FAILED")
})

test_that(".opnca_route_analysis_fim's profile_id filters mode = \"profile\" down to one subject, or 400s for an unknown id", {
  cohort <- new.env(parent = emptyenv())
  cohort$data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6)),
    ACTUAL_TIME = rep(c(0, 0.5, 1, 2, 4, 8), 2),
    CONC = c(0, 8.9, 6.6, 4.1, 1.6, 0.4, 0, 9.5, 7.1, 4.6, 1.9, 0.5),
    DOSE = rep(100, 12), ROUTE = rep("oral", 12), stringsAsFactors = FALSE
  )

  response <- fake_response()
  result <- .opnca_route_analysis_fim(
    fake_request(headers = valid_host()), response, list(mode = "profile", profile_id = "P2"), PORT, cohort
  )
  expect_true(result$ok)
  expect_identical(result$data$mode, "profile")
  expect_identical(result$data$profile_id, "P2")

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_fim(
    fake_request(headers = valid_host()), response2, list(mode = "profile", profile_id = "NOPE"), PORT, cohort
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)
  expect_identical(result2$error$code, "UNKNOWN_PROFILE")
})

test_that(".opnca_route_analysis_fim drops excluded rows before fitting, via excluded_col", {
  # opnca_fim() itself has no excluded-observation argument - the route
  # filters `data` down before ever calling it (opnca-r issue #5's
  # apply-exclusions-from-Outliers follow-up).
  cohort <- new.env(parent = emptyenv())
  cohort$data <- data.frame(
    USUBJID = rep("P1", 6),
    ACTUAL_TIME = c(0, 0.5, 1, 2, 4, 8),
    CONC = c(0, 8.9, 6.6, 4.1, 1.6, 0.4),
    DOSE = rep(100, 6), ROUTE = rep("oral", 6),
    EXCL = c(FALSE, FALSE, FALSE, FALSE, TRUE, FALSE),
    stringsAsFactors = FALSE
  )

  result <- .opnca_route_analysis_fim(
    fake_request(headers = valid_host()), fake_response(),
    list(mode = "profile", excluded_col = "EXCL", max_iterations = 5), PORT, cohort
  )
  expect_true(result$ok)
  expect_false(4 %in% result$data$observed$time)
  expect_identical(nrow(result$data$observed), 5L)
})

test_that(".opnca_route_analysis_outliers runs screen_outliers(), reports a bad column, and surfaces an engine failure", {
  # screen_outliers()'s trajectory-outlier tier requires at least 3 profiles
  # (a Mahalanobis-distance screen needs a cohort to compare against), so
  # this fixture needs a third subject beyond what the FIM/morphometry route
  # tests above use for their own, non-trajectory-screening purposes.
  cohort <- new.env(parent = emptyenv())
  cohort$data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6), rep("P3", 6)),
    ACTUAL_TIME = rep(c(0, 0.5, 1, 2, 4, 8), 3),
    CONC = c(
      0, 8.9, 6.6, 4.1, 1.6, 0.4,
      0, 9.5, 400, 4.6, 1.9, 0.5,
      0, 8.2, 6.1, 3.8, 1.5, 0.3
    ),
    DOSE = rep(100, 18), ROUTE = rep("oral", 18), stringsAsFactors = FALSE
  )

  response <- fake_response()
  result <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), response, list(metrics = list("auclast")), PORT, cohort
  )
  expect_true(result$ok)
  expect_true(is.data.frame(result$data$observation_outliers))
  expect_true(is.data.frame(result$data$trajectory_outliers))

  response2 <- fake_response()
  result2 <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), response2, list(id = "NOPE"), PORT, cohort
  )
  expect_false(result2$ok)
  expect_identical(response2$status, 400L)
  expect_identical(result2$error$code, "UNKNOWN_COLUMN")

  testthat::local_mocked_bindings(screen_outliers = function(...) stop("engine exploded"))
  response3 <- fake_response()
  result3 <- .opnca_route_analysis_outliers(fake_request(headers = valid_host()), response3, list(), PORT, cohort)
  expect_false(result3$ok)
  expect_identical(response3$status, 422L)
  expect_identical(result3$error$code, "ANALYSIS_FAILED")
})

dose_cohort_env <- function() {
  # Six profiles in two dose groups (100 and 200); the second group's concentrations are twice
  # the first's, so pooling them would compare the dose levels with each other.
  env <- new.env(parent = emptyenv())
  base <- c(0, 8.9, 6.6, 4.1, 1.6, 0.4)
  rows <- lapply(1:6, function(i) {
    dose <- if (i <= 3) 100 else 200
    wobble <- 1 + 0.03 * ((i * 7) %% 5 - 2)
    data.frame(
      USUBJID = paste0("P", i), ACTUAL_TIME = c(0, 0.5, 1, 2, 4, 8),
      CONC = base * (dose / 100) * wobble, DOSE = dose, ROUTE = "oral", stringsAsFactors = FALSE
    )
  })
  env$data <- do.call(rbind, rows)
  env
}

test_that("the outliers route compares within groups when group_by is sent, and says so in the response (opnca#72)", {
  env <- dose_cohort_env()
  response <- fake_response()
  result <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), response,
    list(metrics = list("auclast"), group_by = list("DOSE")), PORT, env
  )
  expect_true(result$ok)
  expect_identical(result$data$meta$group_by, "DOSE")
  expect_identical(result$data$strata$stratum, c("DOSE=100", "DOSE=200"))
  expect_identical(result$data$strata$n_profiles, c(3L, 3L))
  expect_true(all(c("tier", "stratum", "status") %in% names(result$data$strata_status)))
  expect_true("stratum" %in% names(result$data$trajectory_outliers))

  # Without group_by the response is the pooled one: no strata, and an empty group_by.
  pooled <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), fake_response(), list(metrics = list("auclast")), PORT, env
  )
  expect_true(pooled$ok)
  expect_null(pooled$data$strata)
  expect_null(pooled$data$strata_status)
  expect_identical(length(pooled$data$meta$group_by), 0L)
  expect_false("stratum" %in% names(pooled$data$trajectory_outliers))

  # An empty list is also the pooled screen.
  empty <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), fake_response(),
    list(metrics = list("auclast"), group_by = list()), PORT, env
  )
  expect_null(empty$data$strata)
})

test_that("the outliers route refuses an unknown group column and passes on the core's message for an unusable one", {
  env <- dose_cohort_env()
  response <- fake_response()
  bad <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), response, list(group_by = list("NOPE")), PORT, env
  )
  expect_false(bad$ok)
  expect_identical(response$status, 400L)
  expect_identical(bad$error$code, "UNKNOWN_COLUMN")
  expect_match(bad$error$message, "NOPE")

  # A column that varies within a profile cannot define a group; the core says why.
  env$data$ARM <- "A"
  env$data$ARM[env$data$USUBJID == "P1" & env$data$ACTUAL_TIME == 1] <- "B"
  response2 <- fake_response()
  varying <- .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), response2, list(group_by = list("ARM")), PORT, env
  )
  expect_false(varying$ok)
  expect_identical(response2$status, 422L)
  expect_identical(varying$error$code, "ANALYSIS_FAILED")
  expect_match(varying$error$message, "constant within")
})

test_that("an Off rule is the NULL rule and an On rule keeps its number (opnca-r#55)", {
  rules <- .opnca_app_build_outlier_rules(list(zscore = "", max_curvature = "", mad = 2.5))
  expect_null(rules$zscore)
  expect_null(rules$max_curvature)
  expect_identical(rules$mad, 2.5)
  # Untouched rules keep point_outlier_rules()'s own defaults.
  defaults <- point_outlier_rules()
  expect_identical(rules$iqr, defaults$iqr)
  expect_identical(rules$dixon_alpha, defaults$dixon_alpha)

  # The request reaches screen_outliers() with the NULL rules, not a large threshold.
  captured <- NULL
  testthat::local_mocked_bindings(screen_outliers = function(...) {
    captured <<- list(...)
    stop("stop here")
  })
  .opnca_route_analysis_outliers(
    fake_request(headers = valid_host()), fake_response(),
    list(zscore = "", mad = "", iqr = "", dixon_alpha = "", grubbs_alpha = "", max_curvature = ""),
    PORT, dose_cohort_env()
  )
  expect_s3_class(captured$rules, "opnca_outlier_rules")
  expect_true(all(vapply(unclass(captured$rules), is.null, logical(1))))
})

test_that(".opnca_route_dataset_fingerprint 404s with no dataset and hashes the loaded data stably", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  response <- fake_response()
  result <- .opnca_route_dataset_fingerprint(fake_request(headers = valid_host()), response, PORT, empty_env)
  expect_false(result$ok)
  expect_identical(response$status, 404L)

  env <- new.env(parent = emptyenv())
  env$data <- .opnca_app_load_demo_dataset("cohort_sample.csv")
  env$source_label <- "demo"
  a <- .opnca_route_dataset_fingerprint(fake_request(headers = valid_host()), fake_response(), PORT, env)
  b <- .opnca_route_dataset_fingerprint(fake_request(headers = valid_host()), fake_response(), PORT, env)
  expect_true(a$ok)
  expect_match(a$data$md5, "^[0-9a-f]{32}$")
  expect_identical(a$data$md5, b$data$md5)
  expect_identical(a$data$n_rows, nrow(env$data))

  # Any change to the data (here an exclusion flag) changes the fingerprint.
  env$data$OPNCA_EXCLUDED <- c(TRUE, rep(FALSE, nrow(env$data) - 1L))
  c2 <- .opnca_route_dataset_fingerprint(fake_request(headers = valid_host()), fake_response(), PORT, env)
  expect_false(identical(a$data$md5, c2$data$md5))
})

test_that(".opnca_route_analysis_fim returns curves for the top k candidates in profile mode, selects an exact structure, and ignores top_k elsewhere", {
  cohort <- new.env(parent = emptyenv())
  cohort$data <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
  run <- function(body) {
    .opnca_route_analysis_fim(fake_request(headers = valid_host()), fake_response(), body, PORT, cohort)
  }

  top <- run(list(mode = "profile", profile_id = "cohort-03", top_k = 3L))
  expect_true(top$ok)
  curves <- top$data$fitted_curves
  expect_setequal(unique(curves$rank), 1:3)
  expect_true(all(c("structure", "rank", "time", "concentration") %in% names(curves)))
  expect_true(all(c("structure", "rank", "parameter", "estimate", "rse_pct") %in% names(top$data$candidate_parameters)))

  # Without top_k the result is unchanged.
  plain <- run(list(mode = "profile", profile_id = "cohort-03"))
  expect_null(plain$data$fitted_curves)

  # Any ranked structure can be fitted on its own (opnca#49).
  pick <- plain$data$ranked_candidates$structure[6]
  exact <- run(list(mode = "profile", profile_id = "cohort-03", target_model = pick))
  expect_true(exact$ok)
  expect_identical(exact$data$recommended_structure, pick)
  expect_equal(exact$data$ranked_candidates$deviance[1], plain$data$ranked_candidates$deviance[6])

  # A target that matches nothing is an error the caller is told about.
  response <- fake_response()
  bad <- .opnca_route_analysis_fim(
    fake_request(headers = valid_host()), response,
    list(mode = "profile", profile_id = "cohort-03", target_model = "nope"), PORT, cohort
  )
  expect_false(bad$ok)
  expect_identical(response$status, 422L)

  # top_k is a single-profile feature: cohort mode must not choke on it.
  expect_true(run(list(mode = "cohort", top_k = 3L))$ok)
})

test_that(".opnca_route_analysis_fim leaves excluded observations out, and says so when a whole subject is excluded", {
  cohort <- new.env(parent = emptyenv())
  d <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
  d$OPNCA_EXCLUDED <- d$USUBJID == "cohort-03" & d$ACTUAL_TIME == 4
  cohort$data <- d
  run <- function(body, response = fake_response()) {
    .opnca_route_analysis_fim(fake_request(headers = valid_host()), response, body, PORT, cohort)
  }

  with_all <- run(list(mode = "profile", profile_id = "cohort-03"))
  without <- run(list(mode = "profile", profile_id = "cohort-03", excluded_col = "OPNCA_EXCLUDED"))
  expect_true(without$ok)
  expect_equal(nrow(with_all$data$observed), 8L)
  expect_equal(nrow(without$data$observed), 7L)
  expect_false(4 %in% without$data$observed$time)
  expect_length(without$data$excluded_observations, 1L)
  expect_equal(without$data$excluded_observations[[1]]$time, 4)
  expect_null(with_all$data$excluded_observations)
  expect_false(isTRUE(all.equal(with_all$data$ranked_candidates$aic[1], without$data$ranked_candidates$aic[1])))

  # Every observation of the chosen subject excluded: a clear 400, not "profile not found".
  d$OPNCA_EXCLUDED <- d$USUBJID == "cohort-03"
  cohort$data <- d
  response <- fake_response()
  none <- run(list(mode = "profile", profile_id = "cohort-03", excluded_col = "OPNCA_EXCLUDED"), response)
  expect_false(none$ok)
  expect_identical(response$status, 400L)
  expect_match(none$error$message, "excluded", ignore.case = TRUE)
  expect_false(grepl("not found", none$error$message, ignore.case = TRUE))
})

test_that("each load moves load_id, and a payload carries the source", {
  env <- new.env(parent = emptyenv())
  response <- fake_response()
  first <- .opnca_route_datasets_demo_load(fake_request(headers = valid_host()), response, "theoph_sample.csv", PORT, env)
  second <- .opnca_route_datasets_demo_load(fake_request(headers = valid_host()), response, "theoph_sample.csv", PORT, env)
  expect_gt(second$data$load_id, first$data$load_id)
  expect_identical(first$data$source$file, "theoph_sample.csv")
  expect_identical(first$data$source$kind, "demo")
  fingerprint <- .opnca_route_dataset_fingerprint(fake_request(headers = valid_host()), response, PORT, env)
  expect_identical(fingerprint$data$load_id, second$data$load_id)
})

test_that("the first in-app exclusion is added to the mapped excluded column, never replacing it (opnca-r#49)", {
  env <- profile_env()
  env$data <- rbind(env$data, data.frame(
    USUBJID = c("S2", "S2"), ACTUAL_TIME = c(0, 1), CONC = c(0, 6), DOSE = c(100, 100), ROUTE = c("oral", "oral"),
    stringsAsFactors = FALSE
  ))
  env$data$PRE <- c(TRUE, FALSE, NA, FALSE)
  exclude <- function(body) {
    .opnca_route_dataset_exclude(fake_request(headers = valid_host()), fake_response(), body, PORT, env)
  }

  r1 <- exclude(list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S2", point_times = 1,
                     excluded = "PRE", source = "manual"))
  expect_true(r1$ok)
  # NA counts as not excluded; the preset row keeps its source, the in-app one has its own.
  expect_identical(env$data$OPNCA_EXCLUDED, c(TRUE, FALSE, FALSE, TRUE))
  expect_identical(env$data$OPNCA_EXCLUDED_BY, c("mapping", "", "", "manual"))
  expect_identical(r1$data$by_source, list(manual = 1L, mapping = 1L))
  expect_identical(.opnca_app_exclusion_seed_column(env), "PRE")

  # Restoring never undoes a preset exclusion, and the response says so.
  r2 <- exclude(list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = c("S1", "S2"), point_times = c(0, 1),
                     value = FALSE, source = "manual"))
  expect_identical(r2$data$not_restorable, 1L)
  expect_identical(env$data$OPNCA_EXCLUDED, c(TRUE, FALSE, FALSE, FALSE))
  r3 <- exclude(list(id = "USUBJID", profiles = list("S1"), value = FALSE))
  expect_identical(r3$data$not_restorable, 1L)
  expect_true(env$data$OPNCA_EXCLUDED[1])
  # Excluding a preset row again must not turn it into a restorable manual one.
  exclude(list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S1", point_times = 0, source = "manual"))
  expect_identical(env$data$OPNCA_EXCLUDED_BY[1], "mapping")

  listing <- .opnca_route_dataset_exclusions(
    fake_request(headers = valid_host(), query = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC")),
    fake_response(), PORT, env
  )
  expect_identical(listing$data$mapped_column, "PRE")
  expect_identical(listing$data$rows$source, "mapping")

  # Restore all drops the app's columns; the preset column is the mapping again.
  exclude(list(clear = TRUE))
  expect_false("OPNCA_EXCLUDED" %in% names(env$data))
  expect_null(.opnca_app_exclusion_seed_column(env))
  expect_identical(env$data$PRE, c(TRUE, FALSE, NA, FALSE))
})

test_that("a named excluded column that is not in the data is a 400, and no column behaves as before (opnca-r#49)", {
  env <- profile_env()
  res <- fake_response()
  bad <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), res,
    list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S1", point_times = 1, excluded = "NOPE"), PORT, env
  )
  expect_false(bad$ok)
  expect_identical(res$status, 400L)
  expect_false("OPNCA_EXCLUDED" %in% names(env$data))

  ok <- .opnca_route_dataset_exclude(
    fake_request(headers = valid_host()), fake_response(),
    list(id = "USUBJID", time = "ACTUAL_TIME", point_ids = "S1", point_times = 1), PORT, env
  )
  expect_true(ok$ok)
  expect_identical(ok$data$not_restorable, 0L)
  expect_null(.opnca_app_exclusion_seed_column(env))
})
