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
  expect_identical(result2$data$columns, c("USUBJID", "ACTUAL_TIME"))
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
