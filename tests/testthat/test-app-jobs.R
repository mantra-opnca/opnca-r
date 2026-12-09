# Background analysis jobs (R/app-jobs.R). The routes are exercised in-process
# with a real worker subprocess for the lifecycle tests; the worker needs the
# package on the library path, so those are skipped where it is not installed.
testthat::skip_if_not_installed("plumber2")
testthat::skip_if_not_installed("reqres")
testthat::skip_if_not_installed("processx")

job_request <- function() {
  list(get_header = function(name) list(Host = "127.0.0.1:4242")[[name]], query = list())
}
job_response <- function() new.env(parent = emptyenv())

job_cohort <- function() {
  env <- new.env(parent = emptyenv())
  env$data <- data.frame(
    USUBJID = c(rep("P1", 6), rep("P2", 6)),
    ACTUAL_TIME = rep(c(0, 0.5, 1, 2, 4, 8), 2),
    CONC = c(0, 8.9, 6.6, 4.1, 1.6, 0.4, 0, 9.5, 7.1, 4.6, 1.9, 0.5),
    DOSE = rep(100, 12), ROUTE = rep("oral", 12), stringsAsFactors = FALSE
  )
  env
}

# A stand-in worker process: `code` runs in a plain Rscript, so the lifecycle
# is testable without the package being installed.
fake_launcher <- function(code) {
  function(pkg_root, env_vars, stderr_path) {
    processx::process$new(
      file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e", code),
      env = env_vars, stdout = NULL, stderr = stderr_path, cleanup = TRUE, cleanup_tree = TRUE
    )
  }
}

wait_for_job <- function(job_env, id, timeout = 20) {
  deadline <- Sys.time() + timeout
  repeat {
    res <- .opnca_route_job_status(job_request(), job_response(), id, 4242L, job_env)
    if (res$data$state != "running" || Sys.time() > deadline) return(res)
    Sys.sleep(0.2)
  }
}

test_that("job start rejects an unknown kind and a missing dataset", {
  job_env <- .opnca_new_job_env()
  response <- job_response()
  res <- .opnca_route_job_start(job_request(), response, list(kind = "nope"), 4242L, job_cohort(), job_env)
  expect_false(res$ok)
  expect_identical(response$status, 400L)

  response <- job_response()
  res <- .opnca_route_job_start(
    job_request(), response, list(kind = "fim"), 4242L, new.env(parent = emptyenv()), job_env
  )
  expect_identical(response$status, 404L)
})

test_that("job routes reject a bad Host header and unknown ids", {
  job_env <- .opnca_new_job_env()
  bad <- list(get_header = function(name) "evil.example.com", query = list())
  expect_error(.opnca_route_job_status(bad, job_response(), "x", 4242L, job_env), class = "reqres_problem")
  response <- job_response()
  res <- .opnca_route_job_status(job_request(), response, "missing", 4242L, job_env)
  expect_identical(response$status, 404L)
  expect_identical(res$error$code, "UNKNOWN_JOB")
})

test_that("a job runs through a worker, finishes, and applies post()", {
  skip_on_cran() # starts a child Rscript process (opnca-r#12)
  testthat::local_mocked_bindings(
    .opnca_launch_job_process = function(pkg_root, env_vars, stderr_path) {
      code <- paste0(
        "out <- Sys.getenv('OPNCA_JOB_OUT'); ",
        "saveRDS(list(ok = TRUE, result = list(value = 42)), out)"
      )
      fake_launcher(code)(pkg_root, env_vars, stderr_path)
    },
    .opnca_app_package_root = function() "."
  )
  job_env <- .opnca_new_job_env()
  response <- job_response()
  started <- .opnca_route_job_start(
    job_request(), response, list(kind = "fim", params = list(mode = "cohort")), 4242L, job_cohort(), job_env
  )
  expect_identical(response$status, 202L)
  expect_identical(started$data$state, "running")
  expect_identical(started$data$n_profiles, 2L)

  done <- wait_for_job(job_env, started$data$job_id)
  expect_identical(done$data$state, "done")
  expect_identical(done$data$result$value, 42)
  expect_null(job_env$active)
})

test_that("a worker that dies without a result is reported as failed, with its stderr", {
  skip_on_cran() # starts a child Rscript process (opnca-r#12)
  testthat::local_mocked_bindings(
    .opnca_launch_job_process = fake_launcher("message('boom happened'); quit(status = 3)"),
    .opnca_app_package_root = function() "."
  )
  job_env <- .opnca_new_job_env()
  started <- .opnca_route_job_start(
    job_request(), job_response(), list(kind = "outliers"), 4242L, job_cohort(), job_env
  )
  failed <- wait_for_job(job_env, started$data$job_id)
  expect_identical(failed$data$state, "failed")
  expect_match(failed$data$error, "stopped unexpectedly")
  expect_match(failed$data$error, "boom happened")
})

test_that("a worker-reported error is surfaced as failed", {
  skip_on_cran() # starts a child Rscript process (opnca-r#12)
  testthat::local_mocked_bindings(
    .opnca_launch_job_process = fake_launcher(
      "saveRDS(list(ok = FALSE, message = 'bad fit'), Sys.getenv('OPNCA_JOB_OUT'))"
    ),
    .opnca_app_package_root = function() "."
  )
  job_env <- .opnca_new_job_env()
  started <- .opnca_route_job_start(job_request(), job_response(), list(kind = "fim"), 4242L, job_cohort(), job_env)
  failed <- wait_for_job(job_env, started$data$job_id)
  expect_identical(failed$data$state, "failed")
  expect_identical(failed$data$error, "bad fit")
})

test_that("only one job runs at a time, and cancel kills the worker", {
  skip_on_cran() # starts a child Rscript process (opnca-r#12)
  testthat::local_mocked_bindings(
    .opnca_launch_job_process = fake_launcher("Sys.sleep(60)"),
    .opnca_app_package_root = function() "."
  )
  job_env <- .opnca_new_job_env()
  started <- .opnca_route_job_start(job_request(), job_response(), list(kind = "fim"), 4242L, job_cohort(), job_env)
  id <- started$data$job_id
  process <- job_env$jobs[[id]]$process
  expect_true(process$is_alive())

  response <- job_response()
  second <- .opnca_route_job_start(job_request(), response, list(kind = "outliers"), 4242L, job_cohort(), job_env)
  expect_identical(response$status, 409L)
  expect_identical(second$error$code, "JOB_RUNNING")

  cancelled <- .opnca_route_job_cancel(job_request(), job_response(), id, 4242L, job_env)
  expect_identical(cancelled$data$state, "cancelled")
  process$wait(5000)
  expect_false(process$is_alive())
  expect_null(job_env$active)

  # The slot is free again.
  third <- .opnca_route_job_start(job_request(), job_response(), list(kind = "fim"), 4242L, job_cohort(), job_env)
  expect_identical(third$data$state, "running")
  .opnca_route_job_cancel(job_request(), job_response(), third$data$job_id, 4242L, job_env)
})

test_that(".opnca_job_worker round-trips a real call", {
  job_env <- .opnca_new_job_env()
  prep <- .opnca_prepare_outliers(list(run_trajectory = FALSE, run_metric = FALSE), job_cohort())
  expect_false(isTRUE(prep$failed))
  dir <- .opnca_job_dir(job_env)
  in_path <- file.path(dir, "in.rds")
  out_path <- file.path(dir, "out.rds")
  saveRDS(list(fn_name = prep$fn_name, args = prep$args), in_path)
  .opnca_job_worker(in_path, out_path)
  outcome <- readRDS(out_path)
  expect_true(outcome$ok)
  expect_true(is.list(prep$post(outcome$result)))

  saveRDS(list(fn_name = "opnca_fim", args = list(data = data.frame(x = 1))), in_path)
  suppressWarnings(.opnca_job_worker(in_path, out_path))
  expect_false(readRDS(out_path)$ok)
})
