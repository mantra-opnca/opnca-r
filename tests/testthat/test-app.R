# opnca_app()'s dependencies are Suggests-only (opt-in feature) - a CRAN-style
# check legitimately runs without them present (_R_CHECK_FORCE_SUGGESTS_ is
# off in this package's own CI for exactly this reason). Every test in this
# file that actually exercises OpncaAppSession/opnca_app()/.run_app_server()
# needs all of them, so skip cleanly rather than error when they're absent.
for (pkg in .opnca_app_required_packages()) {
  testthat::skip_if_not_installed(pkg)
}

test_that(".opnca_app_check_packages_installed passes when every dependency is present", {
  expect_true(.opnca_app_check_packages_installed())
})

test_that(".opnca_app_check_packages_installed reports every missing package by name", {
  fake_missing <- c("definitely.not.a.real.package.abc123", "also.not.a.real.package.xyz789")
  err <- tryCatch(
    .opnca_app_check_packages_installed(c("plumber2", fake_missing)),
    error = function(e) e
  )
  expect_s3_class(err, "error")
  expect_match(conditionMessage(err), fake_missing[1], fixed = TRUE)
  expect_match(conditionMessage(err), fake_missing[2], fixed = TRUE)
  expect_false(grepl("plumber2", conditionMessage(err)))
})

test_that("opnca_app() rejects a non-loopback host before doing anything else", {
  expect_error(opnca_app(host = "0.0.0.0"), "only supports binding")
})

test_that("opnca_app() rejects non-data-frame data", {
  expect_error(opnca_app(data = list(a = 1)), "must be a data frame")
})

test_that("opnca_app() refuses to bind an already-occupied port", {
  port <- .opnca_app_find_free_port()
  srv <- httpuv::startServer("127.0.0.1", port, list(call = function(req) list(status = 200L, body = "ok")))
  on.exit(httpuv::stopServer(srv), add = TRUE)
  expect_error(opnca_app(port = port, browse = FALSE), "already in use")
})

fake_processx <- function(alive = TRUE) {
  killed <- new.env()
  killed$value <- FALSE
  list(
    is_alive = function() alive && !killed$value,
    kill_tree = function() {
      killed$value <<- TRUE
      invisible(NULL)
    },
    read_all_output = function() "stdout line 1\nstdout line 2",
    read_all_error = function() "stderr line 1",
    .killed = killed
  )
}

test_that("OpncaAppSession tracks liveness and stops cleanly", {
  proc <- fake_processx()
  session <- OpncaAppSession$new(process = proc, host = "127.0.0.1", port = 4242L)

  expect_true(session$is_alive())
  expect_identical(session$url(), "http://127.0.0.1:4242/")

  logs <- session$logs()
  expect_true(any(grepl("stdout line 1", logs)))
  expect_true(any(grepl("stderr line 1", logs)))

  session$stop()
  expect_false(session$is_alive())

  printed <- capture.output(print(session))
  expect_true(any(grepl("alive: FALSE", printed)))
})

test_that("OpncaAppSession$url() includes the base path (#24)", {
  session <- OpncaAppSession$new(process = fake_processx(), host = "127.0.0.1", port = 4242L, base_path = "/apps/opnca/")
  expect_identical(session$url(), "http://127.0.0.1:4242/apps/opnca/")
})

test_that("opnca_app() rejects an invalid base path or allowed host before launching", {
  expect_error(opnca_app(base_path = "https://x/", browse = FALSE), "URL path")
  expect_error(opnca_app(allowed_hosts = "https://x/", browse = FALSE), "host:port")
})

test_that(".run_app_server passes the base path and allowed hosts from its env vars to the API (#24)", {
  testthat::local_mocked_bindings(api_run = function(...) invisible(NULL), .package = "plumber2")
  built_config <- NULL
  testthat::local_mocked_bindings(
    .opnca_build_api = function(dataset_env, port, ..., config) {
      built_config <<- config
      list()
    }
  )
  withr::with_envvar(
    c(
      OPNCA_APP_HOST = "127.0.0.1", OPNCA_APP_PORT = "4242", OPNCA_APP_DATA_PATH = "",
      OPNCA_APP_BASE_PATH = "/apps/opnca/", OPNCA_APP_ALLOWED_HOSTS = "proxy.example,wb.example:8443"
    ),
    .run_app_server()
  )
  expect_identical(built_config$base_path, "/apps/opnca/")
  expect_identical(built_config$allowed_hosts, c("proxy.example", "wb.example:8443"))
})

test_that("OpncaAppSession$stop() is a no-op when the process is already dead", {
  proc <- fake_processx(alive = FALSE)
  session <- OpncaAppSession$new(process = proc, host = "127.0.0.1", port = 4242L)
  expect_false(session$is_alive())
  session$stop()
  expect_false(proc$.killed$value)
})

test_that("OpncaAppSession$browse() errors once the session is no longer alive", {
  proc <- fake_processx(alive = FALSE)
  session <- OpncaAppSession$new(process = proc, host = "127.0.0.1", port = 4242L)
  expect_error(session$browse(), "no longer running")
})

test_that("OpncaAppSession$browse() prefers a viewer option when set, else browseURL()", {
  proc <- fake_processx(alive = TRUE)
  session <- OpncaAppSession$new(process = proc, host = "127.0.0.1", port = 4242L)

  viewer_called_with <- NULL
  withr::with_options(list(viewer = function(url) viewer_called_with <<- url), {
    session$browse()
  })
  expect_identical(viewer_called_with, session$url())

  browse_called_with <- NULL
  testthat::local_mocked_bindings(browseURL = function(url, ...) browse_called_with <<- url, .package = "utils")
  withr::with_options(list(viewer = NULL), {
    session$browse()
  })
  expect_identical(browse_called_with, session$url())
})

test_that("stop_opnca_app() dispatches to the session's own $stop() for a session object", {
  proc <- fake_processx()
  session <- OpncaAppSession$new(process = proc, host = "127.0.0.1", port = 4242L)
  stop_opnca_app(session)
  expect_false(session$is_alive())
})

test_that("stop_opnca_app() dispatches to the port-based recovery path for a bare port", {
  called_with <- NULL
  testthat::local_mocked_bindings(
    .opnca_stop_app_on_port = function(host, port) called_with <<- list(host = host, port = port)
  )
  stop_opnca_app(5555L)
  expect_identical(called_with, list(host = "127.0.0.1", port = 5555L))
})

test_that(".run_app_server reads its env-var configuration and calls plumber2::api_run once, without binding a real socket", {
  captured <- NULL
  testthat::local_mocked_bindings(
    api_run = function(api, host, port, block, showcase) {
      captured <<- list(host = host, port = port, block = block, showcase = showcase)
    },
    .package = "plumber2"
  )

  port <- .opnca_app_find_free_port()
  withr::with_envvar(
    c(OPNCA_APP_HOST = "127.0.0.1", OPNCA_APP_PORT = as.character(port), OPNCA_APP_DATA_PATH = ""),
    {
      .run_app_server()
    }
  )
  expect_identical(captured$host, "127.0.0.1")
  expect_identical(captured$port, port)
  expect_true(captured$block)
  expect_false(captured$showcase)
})

test_that(".run_app_server loads a provided data frame from OPNCA_APP_DATA_PATH when set", {
  captured <- NULL
  testthat::local_mocked_bindings(
    api_run = function(api, host, port, block, showcase) captured <<- TRUE,
    .package = "plumber2"
  )

  custom <- data.frame(USUBJID = "Z1", ACTUAL_TIME = 0, CONC = 1, DOSE = 10, ROUTE = "iv_bolus", stringsAsFactors = FALSE)
  data_path <- tempfile(fileext = ".rds")
  saveRDS(custom, data_path)
  on.exit(unlink(data_path))

  port <- .opnca_app_find_free_port()
  # .opnca_build_api() is itself thoroughly covered elsewhere (test-app-server*.R);
  # here it only needs to run far enough to prove .run_app_server() actually
  # read OPNCA_APP_DATA_PATH and built a real dataset_env from it.
  built_with <- NULL
  testthat::local_mocked_bindings(
    .opnca_build_api = function(dataset_env, port, ...) {
      built_with <<- dataset_env
      list()
    }
  )
  withr::with_envvar(
    c(OPNCA_APP_HOST = "127.0.0.1", OPNCA_APP_PORT = as.character(port), OPNCA_APP_DATA_PATH = data_path),
    {
      .run_app_server()
    }
  )
  expect_true(captured)
  expect_equal(built_with$data, custom)
  expect_identical(built_with$source_label, "provided data frame")
})
