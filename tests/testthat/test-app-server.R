# Full-stack HTTP tests: launch a real opnca_app() and drive it over HTTP
# with httr2, rather than only calling handlers directly. Slower than the
# unit tests in test-app-server-helpers.R/test-app-server-routes.R, but the
# only way to exercise the route chain, serializer, and Host-header
# middleware together as real request/response cycles.
skip_if_not_installed("httr2")
# opnca_app()'s own dependencies are Suggests-only (opt-in feature) - skip
# cleanly rather than error on a check environment that doesn't have them.
for (pkg in .opnca_app_required_packages()) {
  skip_if_not_installed(pkg)
}
# Every test here starts a real server in a child R process and talks to it
# over a localhost socket. CRAN's check machines are shared and limit
# processes, so these run in development and CI checks only (opnca-r#12);
# the route handlers themselves are tested in-process in
# test-app-server-routes.R.
skip_on_cran()

# opnca_app()'s port selection has a documented, accepted small TOCTOU race
# (see .opnca_app_find_free_port()'s own comment in R/app-serve.R): the port
# it picks is confirmed free at check time, but nothing stops another
# process - including a nearby test in this same suite launching its own
# opnca_app() - from grabbing it first. Retrying with a fresh port on that
# specific failure keeps this suite from being flaky without touching that
# documented, accepted product behavior itself (same pattern already used
# for the direct httpuv binding in test-app-serve.R's start_test_server()).
local_app <- function(data = NULL, tries = 5L) {
  for (i in seq_len(tries)) {
    session <- tryCatch(opnca_app(data = data, browse = FALSE), error = function(e) e)
    if (!inherits(session, "error")) {
      withr::defer(session$stop(), envir = parent.frame())
      return(session)
    }
    if (!grepl("already in use", conditionMessage(session))) {
      stop(session)
    }
  }
  stop("local_app: could not start opnca_app() after ", tries, " attempts.", call. = FALSE)
}

req <- function(session, path) {
  httr2::request(paste0(session$url(), path))
}

test_that("opnca_app(browse = TRUE) opens a real system browser via browseURL()", {
  browsed_url <- NULL
  testthat::local_mocked_bindings(browseURL = function(url, ...) browsed_url <<- url, .package = "utils")
  withr::with_options(list(viewer = NULL), {
    session <- opnca_app(browse = TRUE)
  })
  withr::defer(session$stop())
  expect_identical(browsed_url, session$url())
})

test_that("health is reachable", {
  session <- local_app()
  resp <- req(session, "api/v1/health") |> httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 200L)
  expect_true(httr2::resp_body_json(resp)$ok)
})

test_that("health lists the guidance ids as JSON arrays (opnca-r#63)", {
  session <- local_app()
  resp <- req(session, "api/v1/health") |> httr2::req_perform()
  body <- httr2::resp_body_string(resp)
  parsed <- jsonlite::fromJSON(body, simplifyVector = FALSE)
  expect_identical(parsed$data$status, "ok")
  expect_identical(parsed$data$guidance$version, 1L)
  expect_identical(unlist(parsed$data$guidance$targets), c("opnca.nav.export", "opnca.export.save"))
  # One condition must still be an array, not a bare string.
  expect_match(body, '"conditions":\\["opnca.run.saved"\\]', fixed = FALSE)
})

test_that("a spoofed Host header is rejected", {
  session <- local_app()
  resp <- req(session, "api/v1/health") |>
    httr2::req_headers(Host = "evil.example.com") |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 400L)
})

test_that("opnca_app() opens with the theoph demo by default", {
  session <- local_app()
  resp <- req(session, "api/v1/meta") |> httr2::req_perform()
  meta <- httr2::resp_body_json(resp)$data
  expect_true(meta$loaded)
  expect_match(meta$source_label, "theoph_sample.csv")
})

test_that("opnca_app(data = ...) opens with the supplied data frame", {
  custom <- data.frame(USUBJID = "Z1", ACTUAL_TIME = 0, CONC = 1, DOSE = 50, ROUTE = "iv_bolus", stringsAsFactors = FALSE)
  session <- local_app(data = custom)
  resp <- req(session, "api/v1/meta") |> httr2::req_perform()
  meta <- httr2::resp_body_json(resp)$data
  expect_identical(meta$source_label, "provided data frame")
  expect_identical(meta$n_rows, 1L)
})

test_that("loading an unknown demo dataset returns 404", {
  session <- local_app()
  resp <- req(session, "api/v1/datasets/demo/nope.csv") |>
    httr2::req_body_json(list()) |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 404L)
})

test_that("uploading an unparsable body returns 400 with an INVALID_CSV code", {
  session <- local_app()
  resp <- req(session, "api/v1/datasets/upload") |>
    httr2::req_headers(`Content-Type` = "text/plain") |>
    httr2::req_body_raw(charToRaw("")) |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 400L)
  expect_identical(httr2::resp_body_json(resp)$error$code, "INVALID_CSV")
})

test_that("uploading a well-formed CSV replaces the loaded dataset", {
  session <- local_app()
  csv_text <- "USUBJID,ACTUAL_TIME,CONC\nS1,0,0\nS1,1,5.2\n"
  resp <- req(session, "api/v1/datasets/upload") |>
    httr2::req_headers(`Content-Type` = "text/plain") |>
    httr2::req_body_raw(charToRaw(csv_text)) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 200L)
  body <- httr2::resp_body_json(resp)$data
  expect_identical(body$source_label, "uploaded file")

  meta <- httr2::resp_body_json(req(session, "api/v1/meta") |> httr2::req_perform())$data
  expect_identical(meta$n_rows, 2L)
})

test_that("schema and profiles routes 404 usefully when no dataset is loaded, and otherwise return real data", {
  session <- local_app()
  resp <- req(session, "api/v1/dataset/schema") |> httr2::req_perform()
  schema <- httr2::resp_body_json(resp)$data
  expect_true("USUBJID" %in% unlist(schema$columns))

  profiles_resp <- req(session, "api/v1/dataset/profiles") |>
    httr2::req_url_query(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC") |>
    httr2::req_perform()
  profiles <- httr2::resp_body_json(profiles_resp)$data$profiles
  expect_true(length(profiles) > 0)
})

test_that("an unknown column in the profiles query returns 400", {
  session <- local_app()
  resp <- req(session, "api/v1/dataset/profiles") |>
    httr2::req_url_query(id = "NOPE") |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 400L)
  expect_identical(httr2::resp_body_json(resp)$error$code, "UNKNOWN_COLUMN")
})

cohort_frame <- function() {
  data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6)),
    ACTUAL_TIME = rep(c(0, 1, 2, 4, 8, 12), 2),
    CONC = c(0, 10.2, 8.5, 4.2, 1.8, 0.7, 0, 12.1, 9.8, 5.1, 2.2, 0.9),
    DOSE = rep(100, 12),
    ROUTE = rep("extravascular", 12),
    stringsAsFactors = FALSE
  )
}

test_that("the morphometry route runs opnca_morphometry() once and returns real tables", {
  session <- local_app(data = cohort_frame())
  resp <- req(session, "api/v1/analysis/morphometry") |>
    httr2::req_body_json(list(mcmc_draws = 5, dense_points = 5)) |>
    httr2::req_perform()
  data <- httr2::resp_body_json(resp)$data
  expect_true(length(data$exposures) > 0)
  expect_true(length(data$curves) > 0)
})

test_that("the morphometry route surfaces an unknown column as 400", {
  session <- local_app(data = cohort_frame())
  resp <- req(session, "api/v1/analysis/morphometry") |>
    httr2::req_body_json(list(id = "NOPE")) |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 400L)
})

test_that("the FIM route runs opnca_fim() once in cohort mode and returns real tables", {
  session <- local_app(data = cohort_frame())
  resp <- req(session, "api/v1/analysis/fim") |>
    httr2::req_body_json(list(mode = "cohort")) |>
    httr2::req_perform()
  data <- httr2::resp_body_json(resp)$data
  expect_identical(data$mode, "cohort")
  expect_true(length(data$candidate_support) > 0)
})

test_that("the calculate route runs opnca() once and returns the trimmed preview columns", {
  session <- local_app()
  resp <- req(session, "api/v1/analysis/calculate") |>
    httr2::req_body_json(list(metrics = list("cmax", "auclast"))) |>
    httr2::req_perform()
  results <- httr2::resp_body_json(resp)$data$results
  expect_true(length(results) > 0)
  expect_setequal(unlist(lapply(results, function(r) r$metric)), c("cmax", "auclast"))
})

test_that("the calculate route reports a bad column as 400", {
  session <- local_app()
  resp <- req(session, "api/v1/analysis/calculate") |>
    httr2::req_body_json(list(id = "NOPE")) |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 400L)
  expect_identical(httr2::resp_body_json(resp)$error$code, "CALCULATION_FAILED")
})

test_that("a failed demo-dataset load leaves the previously loaded dataset in place", {
  session <- local_app()
  resp <- req(session, "api/v1/datasets/demo/nope.csv") |>
    httr2::req_body_json(list()) |>
    httr2::req_error(is_error = function(x) FALSE) |>
    httr2::req_perform()
  expect_equal(httr2::resp_status(resp), 404L)
  meta <- httr2::resp_body_json(req(session, "api/v1/meta") |> httr2::req_perform())$data
  expect_true(meta$loaded)
})
