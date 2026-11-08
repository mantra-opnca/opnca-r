# The app's dose-proportionality view and the job descriptor registry
# (opnca-r#31).
dp_env <- function(data = utils::read.csv(system.file("extdata", "dose_proportionality_sample.csv", package = "opnca"))) {
  env <- new.env(parent = emptyenv())
  .opnca_app_set_dataset(env, data, "demo", .opnca_app_source_info("demo", "dose_proportionality_sample.csv"))
  env
}
dp_req <- function() list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL)
dp_resp <- function() new.env(parent = emptyenv())

test_that("the defaults are exactly opnca_dose_proportionality()'s", {
  f <- formals(opnca_dose_proportionality)
  f$data <- NULL
  expect_identical(.opnca_app_dose_proportionality_defaults(), lapply(f, eval))
  expect_identical(names(.opnca_app_dose_proportionality_defaults()), setdiff(names(formals(opnca_dose_proportionality)), "data"))
})

test_that("the route calls the exported function once and keeps every returned field", {
  env <- dp_env()
  counter <- new.env(parent = emptyenv())
  counter$n <- 0L
  real <- opnca_dose_proportionality
  # Same formals as the real function, which counts its calls.
  counted <- real
  body(counted) <- bquote({
    assign("n", get("n", envir = .(counter)) + 1L, envir = .(counter))
    .(body(real))
  })
  testthat::local_mocked_bindings(opnca_dose_proportionality = counted)
  out <- .opnca_route_analysis_dose_proportionality(dp_req(), dp_resp(), list(), 4242L, env)
  expect_true(out$ok)
  expect_identical(counter$n, 1L)
  direct <- real(env$data)
  r <- out$data
  expect_identical(r$kind, "dose_proportionality")
  for (field in setdiff(names(direct), c("cohorts", "elasticity_segments"))) {
    if (is.double(direct[[field]]) && is.nan(direct[[field]])) {
      expect_null(r[[field]], info = field)
      expect_true(nzchar(r$unavailable[[field]]), info = field)
    } else {
      expect_identical(r[[field]], direct[[field]], info = field)
    }
  }
  expect_equal(r$cohorts, direct$cohorts)
  expect_equal(r$elasticity_segments, direct$elasticity_segments)
  expect_identical(nrow(r$observations), nrow(env$data))
  # Strict and liberal decisions are both reported, with their classifications.
  expect_false(r$strict_is_dose_proportional)
  expect_true(r$liberal_is_dose_proportional)
})

test_that("non-default arguments reach the function", {
  env <- dp_env()
  body <- list(lower_limit = 0.7, upper_limit = 1.43, alpha = 0.1, min_dose = "10", max_dose = 50, curvature_tolerance = 0.2)
  out <- .opnca_route_analysis_dose_proportionality(dp_req(), dp_resp(), body, 4242L, env)
  direct <- opnca_dose_proportionality(env$data, lower_limit = 0.7, upper_limit = 1.43, alpha = 0.1,
                                       min_dose = 10, max_dose = 50, curvature_tolerance = 0.2)
  expect_equal(out$data$gmr_ci_lower, direct$gmr_ci_lower)
  expect_equal(out$data$dose_ratio, direct$dose_ratio)
  expect_equal(out$data$elasticity_segments, direct$elasticity_segments)
  # Blank decision limits mean the observed range.
  blank <- .opnca_route_analysis_dose_proportionality(dp_req(), dp_resp(), list(min_dose = "", max_dose = NULL), 4242L, env)
  expect_equal(blank$data$dose_ratio, opnca_dose_proportionality(env$data)$dose_ratio)
})

test_that("invalid inputs give stable 4xx codes", {
  code <- function(body = list(), data = NULL) {
    env <- if (is.null(data)) dp_env() else dp_env(data)
    response <- dp_resp()
    out <- .opnca_route_analysis_dose_proportionality(dp_req(), response, body, 4242L, env)
    expect_identical(response$status, 400L)
    out$error$code
  }
  d <- utils::read.csv(system.file("extdata", "dose_proportionality_sample.csv", package = "opnca"))
  expect_identical(code(list(metric_value = "AUC")), "UNKNOWN_COLUMN")
  text <- d
  text$METRIC_VALUE <- as.character(text$METRIC_VALUE)
  text$METRIC_VALUE[2] <- "<LLOQ"
  expect_identical(code(data = text), "NOT_NUMERIC")
  na <- d
  na$METRIC_VALUE[3] <- NA
  expect_identical(code(data = na), "NOT_FINITE")
  zero <- d
  zero$DOSE[1] <- 0
  expect_identical(code(data = zero), "NOT_POSITIVE")
  one <- d[d$DOSE == d$DOSE[1], ]
  expect_identical(code(data = one), "TOO_FEW_DOSES")
  expect_identical(code(list(lower_limit = 1.1)), "INVALID_BOUNDS")
  expect_identical(code(list(liberal_upper_limit = 0.9)), "INVALID_BOUNDS")
  expect_identical(code(list(alpha = 0)), "INVALID_ALPHA")
  expect_identical(code(list(curvature_tolerance = -1)), "INVALID_TOLERANCE")
  expect_identical(code(list(min_dose = 50, max_dose = 10)), "INVALID_DOSE_RANGE")
  expect_identical(code(list(min_dose = -5)), "INVALID_DOSE_RANGE")
  missing <- dp_resp()
  .opnca_route_analysis_dose_proportionality(dp_req(), missing, list(), 4242L, new.env(parent = emptyenv()))
  expect_identical(missing$status, 404L)
})

test_that("the dose-proportionality demo is offered and opens its view", {
  demos <- .opnca_route_datasets_demo_list(dp_req(), 4242L)$data$datasets
  expect_true("dose_proportionality_sample.csv" %in% demos$name)
  expect_identical(demos$view[demos$name == "dose_proportionality_sample.csv"], "dose-proportionality")
  other_views <- demos$view[!(demos$name %in% c("dose_proportionality_sample.csv", "be_2x2_sample.csv"))]
  expect_identical(unique(other_views), "")
})

test_that("jobs come from one descriptor registry, and unknown kinds are named", {
  registry <- .opnca_job_registry()
  expect_setequal(names(registry), c("fim", "outliers"))
  for (kind in names(registry)) {
    expect_true(is.function(registry[[kind]]$prepare), info = kind)
    expect_true(nzchar(registry[[kind]]$label), info = kind)
  }
  expect_identical(.opnca_job_kinds(), c("fim", "outliers"))
  expect_identical(.opnca_job_progress_label(list(kind = "outliers")), "Screening for outliers")
  response <- dp_resp()
  job_env <- .opnca_new_job_env()
  out <- .opnca_route_job_start(dp_req(), response, list(kind = "dose_proportionality"), 4242L, dp_env(), job_env)
  expect_identical(response$status, 400L)
  expect_match(out$error$message, '"fim", "outliers"')
})
