# The app carries the caller-declared unit labels (opnca-r#32): an optional `units` object in
# the request, validated like opnca_units(), passed to opnca() / screen_outliers() /
# opnca_morphometry(), recorded with the run and written into the saved call. Labels only.
cohort_df <- function() {
  utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}

base_body <- list(
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
  metrics = list("cmax", "auclast", "cl_f")
)
custom <- list(concentration = "nmol/L", time = "day", dose = "µg/kg")

test_that("a request without units uses the defaults, and a units object is validated", {
  expect_identical(.opnca_app_units(NULL), opnca_units())
  expect_identical(.opnca_app_units(list()), opnca_units())
  u <- .opnca_app_units(list(units = list(concentration = " nmol/L ", time = "day", dose = "mg")))
  expect_identical(u, opnca_units("nmol/L", "day", "mg"))
  expect_error(.opnca_app_units(list(units = list(concentration = "", time = "h", dose = "mg"))),
               "units\\$concentration must not be empty")
  expect_error(.opnca_app_units(list(units = list(concentration = "ng/mL", time = "h"))),
               "exactly concentration, time and dose")
  expect_error(.opnca_app_units(list(units = "ng/mL")), "opnca_units\\(\\)")
})

test_that("calculate labels results with the request's units and changes no value", {
  d <- cohort_df()
  default <- .opnca_app_run_calculate_full(d, base_body)
  labelled <- .opnca_app_run_calculate_full(d, c(base_body, list(units = custom)))
  expect_identical(default$results$value, labelled$results$value)
  expect_identical(default$results$unit[default$results$metric == "cmax"][1], "ng/mL")
  u <- stats::setNames(labelled$results$unit, labelled$results$metric)
  expect_identical(u[["cmax"]], "nmol/L")
  expect_identical(u[["auclast"]], "nmol/L*day")
  expect_identical(u[["cl_f"]], "µg/kg/(nmol/L*day)")
  expect_identical(labelled$fit$call_args$units, do.call(opnca_units, custom))
  expect_true(all(labelled$summary$unit %in% c("nmol/L", "nmol/L*day", "µg/kg/(nmol/L*day)")))
})

test_that("an invalid units object stops the calculation with a message naming the label", {
  expect_error(
    .opnca_app_run_calculate_full(cohort_df(), c(base_body, list(units = list(concentration = "ng/mL", time = "h", dose = "")))),
    "units\\$dose must not be empty"
  )
})

test_that("the terminal-phase fit takes the same units", {
  d <- cohort_df()
  expect_no_error(.opnca_app_terminal_fit(d, list(units = custom)))
  expect_error(.opnca_app_terminal_fit(d, list(units = list(concentration = "", time = "h", dose = "mg"))),
               "units\\$concentration")
})

test_that("outlier screening and morphometry requests carry the units to the analysis", {
  env <- new.env(parent = emptyenv())
  env$data <- cohort_df()
  prep <- .opnca_prepare_outliers(list(units = custom, run_trajectory = FALSE, run_metric = FALSE), env)
  expect_false(isTRUE(prep$failed))
  expect_identical(prep$args$units, do.call(opnca_units, custom))
  bad <- .opnca_prepare_outliers(list(units = list(concentration = "", time = "h", dose = "mg")), env)
  expect_true(isTRUE(bad$failed))
  expect_identical(bad$status, 400L)
  expect_match(bad$envelope$error$message, "units\\$concentration")
  default <- .opnca_prepare_outliers(list(run_trajectory = FALSE, run_metric = FALSE), env)
  expect_identical(default$args$units, opnca_units())
})

test_that("the saved call states the labels, defaults included, like every other option", {
  d <- cohort_df()
  labelled <- .opnca_app_run_calculate_full(d, c(base_body, list(units = custom)))$fit
  call_text <- paste(.opnca_app_render_call_effective(.opnca_app_effective_settings(labelled)), collapse = "\n")
  expect_match(
    call_text,
    'units = opnca_units(concentration = "nmol/L", time = "day", dose = "µg/kg")',
    fixed = TRUE
  )
  # The recorded settings carry the labels as plain text.
  expect_identical(.opnca_app_effective_settings(labelled)$units,
                   list(concentration = "nmol/L", time = "day", dose = "µg/kg"))

  plain <- .opnca_app_run_calculate_full(d, base_body)$fit
  plain_text <- paste(.opnca_app_render_call_effective(.opnca_app_effective_settings(plain)), collapse = "\n")
  expect_match(
    plain_text,
    'units = opnca_units(concentration = "ng/mL", time = "h", dose = "mg")',
    fixed = TRUE
  )
})

test_that("the generated call runs and reproduces the labelled results", {
  d <- cohort_df()
  fit <- .opnca_app_run_calculate_full(d, c(base_body, list(units = custom)))$fit
  lines <- .opnca_app_render_call_effective(.opnca_app_effective_settings(fit), data_name = "d")
  replay <- eval(parse(text = paste(lines, collapse = "\n")))
  expect_identical(as.data.frame(replay)$unit, as.data.frame(fit)$unit)
})
