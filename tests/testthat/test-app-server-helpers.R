test_that("%||% substitutes only for NULL or an empty string", {
  expect_identical(NULL %||% "default", "default")
  expect_identical("" %||% "default", "default")
  expect_identical("value" %||% "default", "value")
  expect_identical(0 %||% "default", 0)
  expect_identical(FALSE %||% "default", FALSE)
})

test_that("envelope helpers build the expected shape", {
  ok <- .opnca_ok_envelope(list(x = 1))
  expect_true(ok$ok)
  expect_identical(ok$data, list(x = 1))
  expect_null(ok$error)

  err <- .opnca_error_envelope("SOME_CODE", "a message")
  expect_false(err$ok)
  expect_null(err$data)
  expect_identical(err$error, list(code = "SOME_CODE", message = "a message"))
})

test_that("demo dataset listing and loading", {
  demos <- .opnca_app_demo_datasets()
  expect_true(all(c("theoph_sample.csv", "cohort_sample.csv") %in% names(demos)))

  loaded <- .opnca_app_load_demo_dataset("theoph_sample.csv")
  expect_true(is.data.frame(loaded))
  expect_true(nrow(loaded) > 0)

  expect_null(.opnca_app_load_demo_dataset("does-not-exist.csv"))
})

test_that("upload size cap is a sane positive number", {
  expect_true(.opnca_app_max_upload_bytes() > 0)
})

test_that(".opnca_app_read_uploaded_csv parses CSV text", {
  parsed <- .opnca_app_read_uploaded_csv("a,b\n1,2\n3,4\n")
  expect_equal(dim(parsed), c(2, 2))
  expect_identical(names(parsed), c("a", "b"))
})

test_that(".opnca_app_dataset_summary reflects loaded/unloaded state", {
  env_empty <- new.env(parent = emptyenv())
  env_empty$data <- NULL
  env_empty$source_label <- NULL
  summary_empty <- .opnca_app_dataset_summary(env_empty)
  expect_false(summary_empty$loaded)
  expect_identical(summary_empty$n_rows, 0L)
  expect_identical(summary_empty$n_columns, 0L)

  env_loaded <- new.env(parent = emptyenv())
  env_loaded$data <- data.frame(a = 1:3, b = c("x", "y", "z"))
  env_loaded$source_label <- "demo: x.csv"
  summary_loaded <- .opnca_app_dataset_summary(env_loaded)
  expect_true(summary_loaded$loaded)
  expect_identical(summary_loaded$n_rows, 3L)
  expect_identical(summary_loaded$n_columns, 2L)
  expect_identical(summary_loaded$source_label, "demo: x.csv")
})

test_that(".opnca_app_schema reports column names/types, preserved as a named list", {
  df <- data.frame(USUBJID = 1L, ACTUAL_TIME = 1.5, ROUTE = "oral", stringsAsFactors = FALSE)
  schema <- .opnca_app_schema(df)
  expect_identical(as.character(schema$columns), names(df))
  expect_identical(schema$types$USUBJID, "integer")
  expect_identical(schema$types$ACTUAL_TIME, "numeric")
  expect_identical(schema$types$ROUTE, "character")
  expect_identical(schema$n_rows, 1L)
})

test_that(".opnca_app_preview truncates to n rows", {
  df <- data.frame(x = 1:20)
  expect_equal(nrow(.opnca_app_preview(df, n = 5L)), 5L)
  expect_equal(nrow(.opnca_app_preview(df)), 10L)
})

test_that(".opnca_app_dataset_loaded_payload bundles report/schema/preview", {
  df <- data.frame(USUBJID = "S1", ACTUAL_TIME = 0, CONC = 1, DOSE = 100, ROUTE = "extravascular", stringsAsFactors = FALSE)
  payload <- .opnca_app_dataset_loaded_payload(df, "demo: x.csv")
  expect_identical(payload$source_label, "demo: x.csv")
  expect_identical(payload$report$standard_detected, "opnca")
  expect_identical(as.character(payload$schema$columns), names(df))
  expect_equal(nrow(payload$preview), 1L)
})

test_that(".opnca_app_require_dataset guards a genuinely empty dataset_env", {
  empty_env <- new.env(parent = emptyenv())
  empty_env$data <- NULL
  guard <- .opnca_app_require_dataset(empty_env)
  expect_false(guard$ok)
  expect_identical(guard$error$code, "NO_DATASET")

  loaded_env <- new.env(parent = emptyenv())
  loaded_env$data <- data.frame(x = 1)
  expect_null(.opnca_app_require_dataset(loaded_env))
})

test_that(".opnca_app_missing_columns reports only absent, non-empty column names", {
  df <- data.frame(a = 1, b = 2)
  expect_identical(.opnca_app_missing_columns(df, c("a", "c")), "c")
  expect_identical(.opnca_app_missing_columns(df, c("a", "b")), character(0))
  expect_identical(.opnca_app_missing_columns(df, c("a", NA, "")), character(0))
})

test_that(".opnca_app_profile_records builds tidy id/time/concentration(+dose/route) rows", {
  df <- data.frame(
    USUBJID = c("S1", "S1"), ACTUAL_TIME = c(0, 1), CONC = c(0, 5), DOSE = c(100, 100), ROUTE = c("oral", "oral"),
    stringsAsFactors = FALSE
  )
  minimal <- .opnca_app_profile_records(df, "USUBJID", "ACTUAL_TIME", "CONC")
  expect_identical(names(minimal), c("id", "time", "concentration"))

  full <- .opnca_app_profile_records(df, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE")
  expect_identical(names(full), c("id", "time", "concentration", "dose", "route"))

  ignored <- .opnca_app_profile_records(df, "USUBJID", "ACTUAL_TIME", "CONC", "NOPE", "ALSO_NOPE")
  expect_identical(names(ignored), c("id", "time", "concentration"))
})

test_that(".opnca_app_merge_args overrides defaults by type, ignoring unknown/NULL fields", {
  defaults <- list(a = 1L, b = "x", c = 2.5)
  merged <- .opnca_app_merge_args(defaults, list(a = "3", b = "y", d = "ignored"))
  expect_identical(merged$a, 3L)
  expect_identical(merged$b, "y")
  expect_identical(merged$c, 2.5)
  expect_null(merged$d)

  unchanged <- .opnca_app_merge_args(defaults, list(a = NULL))
  expect_identical(unchanged$a, 1L)
})

test_that("morphometry/fim/calculate default lists have the expected shape", {
  morph <- .opnca_app_morphometry_defaults()
  expect_identical(morph$id, "USUBJID")
  expect_identical(morph$mcmc_draws, 20L)

  fim <- .opnca_app_fim_defaults()
  expect_identical(fim$mode, "cohort")
  expect_null(fim$target_model)

  cols <- .opnca_app_calculate_column_defaults()
  expect_identical(cols$concentration, "CONC")

  expect_identical(.opnca_app_calculate_default_metrics(), c("cmax", "tmax", "auclast", "lambda_z", "half_life"))

  terminal_defaults <- .opnca_app_terminal_rule_defaults()
  expect_identical(terminal_defaults$compatibility, "pknca")
})

test_that(".opnca_app_run_calculate runs opnca() and returns the trimmed core columns", {
  df <- data.frame(
    USUBJID = c("S1", "S1", "S1"), ACTUAL_TIME = c(0, 1, 4), CONC = c(0, 10, 2),
    DOSE = c(100, 100, 100), ROUTE = c("extravascular", "extravascular", "extravascular"),
    stringsAsFactors = FALSE
  )
  result <- .opnca_app_run_calculate(df, list(metrics = list("cmax", "tmax")))
  expect_identical(names(result), c("profile_id", "metric", "estimand", "value", "unit", "status"))
  expect_setequal(result$metric, c("cmax", "tmax"))
})

test_that(".opnca_app_run_calculate uses default metrics and column names when body is empty", {
  df <- data.frame(
    USUBJID = c("S1", "S1"), ACTUAL_TIME = c(0, 1), CONC = c(0, 10), DOSE = c(100, 100), ROUTE = c("extravascular", "extravascular"),
    stringsAsFactors = FALSE
  )
  result <- .opnca_app_run_calculate(df, NULL)
  expect_setequal(result$metric, .opnca_app_calculate_default_metrics())
})

test_that(".opnca_app_run_calculate applies custom terminal-phase options and rejects an unknown column", {
  df <- data.frame(
    USUBJID = rep("S1", 5), ACTUAL_TIME = c(0, 1, 2, 4, 8), CONC = c(0, 10, 8, 4, 1),
    DOSE = rep(100, 5), ROUTE = rep("extravascular", 5), stringsAsFactors = FALSE
  )
  result <- .opnca_app_run_calculate(df, list(
    metrics = list("lambda_z"),
    terminal = list(min_points = 2, exclude_tmax = TRUE, min_adjusted_r2 = 0.5)
  ))
  expect_identical(result$metric, "lambda_z")

  expect_error(
    .opnca_app_run_calculate(df, list(id = "NOPE")),
    "Column\\(s\\) not found"
  )
})

test_that(".opnca_app_schema always serializes columns as an array, even for one column", {
  testthat::skip_if_not_installed("jsonlite")
  one <- jsonlite::toJSON(.opnca_app_schema(data.frame(x = 1:2)), auto_unbox = TRUE)
  expect_match(as.character(one), '"columns":\\["x"\\]')
  two <- jsonlite::toJSON(.opnca_app_schema(data.frame(x = 1:2, y = 3:4)), auto_unbox = TRUE)
  expect_match(as.character(two), '"columns":\\["x","y"\\]')
})
