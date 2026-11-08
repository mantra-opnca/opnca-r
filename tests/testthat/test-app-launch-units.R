# Launcher-declared unit labels (opnca-r#56): a preset `units` key, locked on the page and on
# every route, a gate for sessions that must not assume the default labels, and the source of the
# labels in the record. Labels only: nothing is converted, inferred or rescaled.
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

lu_req <- function() list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL, query = list())
lu_resp <- function() new.env(parent = emptyenv())

lu_data <- function() {
  utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}
ug <- list(concentration = "ug/L", time = "min", dose = "ug")

# A run folder with the cohort sample as input and an opnca_serve() session over it.
lu_session <- function(data = lu_data(), ...) {
  run <- tempfile("opnca-units-")
  dir.create(file.path(run, "input"), recursive = TRUE)
  csv <- file.path(run, "input", "analysis.csv")
  utils::write.csv(data, csv, row.names = FALSE)
  s <- .opnca_serve_prepare(csv, port = 4242L, output_dir = run, ...)
  list(run = run, csv = csv, env = s$dataset_env, session = s)
}

lu_body <- list(
  id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
  metrics = list("cmax", "auclast", "cl_f"),
  blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude"
)

lu_save <- function(s, config_id) {
  .opnca_route_export_save(
    lu_req(), lu_resp(),
    list(config_id = config_id, figure_names = list(), figure_formats = list(), figure_data = list()),
    4242L, s$env
  )
}

# ---- Preset parsing ---------------------------------------------------------------------

test_that("a preset units key is validated like opnca_units(): exactly three names, the same label rules", {
  d <- lu_data()
  ok <- .opnca_app_read_preset_mapping(list(units = ug), d)
  expect_identical(ok$units, ug)
  # from JSON, and with the labels trimmed
  path <- tempfile(fileext = ".json")
  writeLines('{"units": {"concentration": " ug/L ", "time": "min", "dose": "ug"}}', path)
  expect_identical(.opnca_app_read_preset_mapping(path, d)$units, ug)
  expect_identical(.opnca_app_read_preset_mapping(list(units = opnca_units("ug/L", "min", "ug")), d)$units, ug)

  expect_error(.opnca_app_read_preset_mapping(list(units = list(concentration = "ug/L", time = "min")), d),
               "`mapping\\$units` is not valid.*exactly concentration, time and dose")
  expect_error(.opnca_app_read_preset_mapping(list(units = c(ug, list(volume = "mL"))), d),
               "`mapping\\$units` is not valid.*exactly concentration, time and dose")
  expect_error(.opnca_app_read_preset_mapping(list(units = list(concentration = "ug/L", time = "min", dose = "")), d),
               "`mapping\\$units` is not valid.*units\\$dose must not be empty")
  expect_error(.opnca_app_read_preset_mapping(list(units = list(concentration = "ug/L", time = "a\nb", dose = "ug")), d),
               "units\\$time must not contain control characters")
  expect_error(.opnca_app_read_preset_mapping(list(units = strrep("x", 65L)), d), "`mapping\\$units` is not valid")
  # a bad preset refuses the launch itself
  expect_error(lu_session(mapping = list(units = list(concentration = "ug/L"))), "`mapping\\$units` is not valid")
})

test_that("preset units live on the config, not in the column mapping, and reach the page", {
  s <- lu_session(mapping = list(units = ug))
  expect_identical(s$session$config$preset_units, ug)
  expect_null(s$session$config$preset_mapping)
  pub <- .opnca_app_public_config(s$session$config)
  expect_identical(pub$units, ug)
  expect_identical(pub$units_source, "preset")
  expect_false(pub$require_explicit_units)

  both <- lu_session(mapping = list(id = "USUBJID", units = ug))
  expect_identical(both$session$config$preset_mapping, list(id = "USUBJID"))

  none <- lu_session()
  pub <- .opnca_app_public_config(none$session$config)
  expect_null(pub$units)
  expect_null(pub$units_source)
})

test_that("require_explicit_units is validated, off by default and implied by require_explicit_settings", {
  d <- lu_session()
  expect_error(.opnca_serve_prepare(d$csv, require_explicit_units = NA), "require_explicit_units.*TRUE or FALSE")
  expect_false(d$session$config$require_explicit_units)
  expect_true(lu_session(require_explicit_units = TRUE)$session$config$require_explicit_units)
  strict <- lu_session(require_explicit_settings = TRUE)
  expect_true(strict$session$config$require_explicit_units)
  expect_true(.opnca_app_public_config(strict$session$config)$require_explicit_units)
  # the BLQ-rules-only requirement does not imply it
  expect_false(lu_session(require_blq_rules = TRUE)$session$config$require_explicit_units)
})

# ---- The resolver ----------------------------------------------------------------------

test_that("units resolve to the preset, the request or the defaults, and say which", {
  config_preset <- list(preset_units = ug)
  r <- .opnca_app_resolve_units(config_preset, list())
  expect_identical(c(r$source, unclass(r$units)$time), c("preset", "min"))
  expect_identical(r$body$units, ug)
  # the preset's own labels, repeated, are not a change
  expect_identical(.opnca_app_resolve_units(config_preset, list(units = ug))$source, "preset")
  locked <- .opnca_app_resolve_units(config_preset, list(units = list(concentration = "ng/mL", time = "min", dose = "ug")))
  expect_identical(locked$error$code, "UNITS_LOCKED")
  expect_match(locked$error$message, "ug/L.*min.*ug")
  invalid <- .opnca_app_resolve_units(config_preset, list(units = list(concentration = "", time = "min", dose = "ug")))
  expect_identical(invalid$error$code, "INVALID_UNITS")

  free <- .opnca_app_resolve_units(list(), list())
  expect_identical(free$source, "default")
  expect_identical(free$body$units, list(concentration = "ng/mL", time = "h", dose = "mg"))
  expect_identical(.opnca_app_resolve_units(list(), list(units = ug))$source, "page")
  expect_identical(.opnca_app_resolve_units(NULL, list(units = ug))$source, "page")
  # the default words, named, are the defaults where nothing is required, and a choice where it is
  defaults <- list(concentration = "ng/mL", time = "h", dose = "mg")
  expect_identical(.opnca_app_resolve_units(list(), list(units = defaults))$source, "default")
  expect_identical(.opnca_app_resolve_units(list(require_explicit_units = TRUE), list(units = defaults))$source, "page")
})

# ---- Routes ----------------------------------------------------------------------------

test_that("a preset-units session labels results with the preset, even when the request names no units", {
  s <- lu_session(mapping = list(units = ug))
  response <- lu_resp()
  out <- .opnca_route_analysis_calculate(lu_req(), response, lu_body, 4242L, s$env)
  expect_true(out$ok)
  expect_null(response$status)
  u <- stats::setNames(out$data$results$unit, out$data$results$metric)
  expect_identical(u[["cmax"]], "ug/L")
  expect_identical(u[["auclast"]], "ug/L*min")
  expect_identical(u[["cl_f"]], "ug/(ug/L*min)")
  # the page sending the preset back is accepted too
  again <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), c(lu_body, list(units = ug)), 4242L, s$env)
  expect_true(again$ok)
})

test_that("a request with different units is refused UNITS_LOCKED on every route that takes them", {
  other <- list(concentration = "nmol/L", time = "day", dose = "mg")
  s <- lu_session(mapping = list(units = ug))
  check <- function(out, response) {
    force(out) # the route runs (and sets the status) before the status is read
    expect_identical(response$status, 400L)
    expect_false(out$ok)
    expect_identical(out$error$code, "UNITS_LOCKED")
  }
  r <- lu_resp()
  check(.opnca_route_analysis_calculate(lu_req(), r, c(lu_body, list(units = other)), 4242L, s$env), r)
  expect_null(s$env$last_result)
  r <- lu_resp()
  check(.opnca_route_analysis_terminal(lu_req(), r, c(lu_body, list(units = other)), 4242L, s$env), r)
  r <- lu_resp()
  check(.opnca_route_analysis_morphometry(lu_req(), r, c(lu_body[1:5], list(units = other)), 4242L, s$env), r)
  r <- lu_resp()
  check(.opnca_route_analysis_outliers(lu_req(), r, c(lu_body[1:5], list(units = other)), 4242L, s$env), r)

  be <- lu_session(
    data = utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca")),
    mapping = list(units = ug)
  )
  be_body <- list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    period = "PERIOD", treatment = "TREATMENT", units = other
  )
  r <- lu_resp()
  check(.opnca_route_analysis_bioequivalence(lu_req(), r, be_body, 4242L, be$env), r)
  r <- lu_resp()
  check(.opnca_route_analysis_bioequivalence_design(lu_req(), r, be_body, 4242L, be$env), r)

  dp <- lu_session(
    data = utils::read.csv(system.file("extdata", "dose_proportionality_sample.csv", package = "opnca")),
    mapping = list(units = ug)
  )
  r <- lu_resp()
  check(.opnca_route_analysis_dose_proportionality(lu_req(), r, list(units = other), 4242L, dp$env), r)
  # without `units` neither analysis (which take no labels) is affected
  expect_true(.opnca_route_analysis_dose_proportionality(lu_req(), lu_resp(), list(), 4242L, dp$env)$ok)
  expect_true(.opnca_route_analysis_bioequivalence_design(
    lu_req(), lu_resp(), be_body[setdiff(names(be_body), "units")], 4242L, be$env
  )$ok)
})

test_that("an invalid label is 400 INVALID_UNITS on every route, calculate included", {
  bad <- list(concentration = "ng/mL", time = "h", dose = "")
  for (cfg in list(list(), list(mapping = list(units = ug)))) {
    s <- do.call(lu_session, cfg)
    r <- lu_resp()
    out <- .opnca_route_analysis_calculate(lu_req(), r, c(lu_body, list(units = bad)), 4242L, s$env)
    expect_identical(r$status, 400L)
    expect_identical(out$error$code, "INVALID_UNITS")
    expect_match(out$error$message, "units\\$dose must not be empty")
    r <- lu_resp()
    expect_identical(
      .opnca_route_analysis_terminal(lu_req(), r, c(lu_body, list(units = bad)), 4242L, s$env)$error$code, "INVALID_UNITS"
    )
    r <- lu_resp()
    expect_identical(
      .opnca_route_analysis_outliers(lu_req(), r, c(lu_body[1:5], list(units = bad)), 4242L, s$env)$error$code, "INVALID_UNITS"
    )
    r <- lu_resp()
    expect_identical(
      .opnca_route_analysis_morphometry(lu_req(), r, c(lu_body[1:5], list(units = bad)), 4242L, s$env)$error$code, "INVALID_UNITS"
    )
    expect_identical(r$status, 400L)
  }
})

# ---- The require gate ------------------------------------------------------------------

test_that("require_explicit_units refuses calculation until labels are named; a preset or named labels pass", {
  s <- lu_session(require_explicit_units = TRUE)
  for (route in list(
    .opnca_route_analysis_calculate, .opnca_route_analysis_terminal, .opnca_route_analysis_outliers,
    .opnca_route_analysis_morphometry
  )) {
    r <- lu_resp()
    out <- route(lu_req(), r, lu_body, 4242L, s$env)
    expect_identical(r$status, 400L)
    expect_identical(out$error$code, "UNITS_REQUIRED")
    expect_match(out$error$message, "Not set: units")
  }
  expect_null(s$env$last_result)

  # naming the labels, even the default words, is choosing them
  typed <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), c(lu_body, list(units = ug)), 4242L, s$env)
  expect_true(typed$ok)
  defaults <- .opnca_route_analysis_calculate(
    lu_req(), lu_resp(), c(lu_body, list(units = list(concentration = "ng/mL", time = "h", dose = "mg"))), 4242L, s$env
  )
  expect_true(defaults$ok)

  preset <- lu_session(require_explicit_units = TRUE, mapping = list(units = ug))
  expect_true(.opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, preset$env)$ok)
  expect_true(.opnca_route_analysis_terminal(lu_req(), lu_resp(), lu_body, 4242L, preset$env)$ok)
})

test_that("require_explicit_settings also requires the labels, naming them with the other settings", {
  s <- lu_session(require_explicit_settings = TRUE)
  r <- lu_resp()
  out <- .opnca_route_analysis_calculate(lu_req(), r, lu_body, 4242L, s$env)
  expect_identical(r$status, 400L)
  expect_identical(out$error$code, "SETTINGS_REQUIRED")
  expect_match(out$error$message, "Not set: blq_method, units")
  ok <- .opnca_route_analysis_calculate(
    lu_req(), lu_resp(), c(lu_body, list(blq_method = "conventional", units = ug)), 4242L, s$env
  )
  expect_true(ok$ok)
  # a launcher that declares the labels is not asked for them again
  declared <- lu_session(require_explicit_settings = TRUE, mapping = list(units = ug))
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, declared$env)
  expect_identical(out$error$code, "SETTINGS_REQUIRED")
  expect_match(out$error$message, "Not set: blq_method\\.")
  expect_no_match(out$error$message, "units")
})

test_that("a session that requires only rules and units names both, under the rules code", {
  s <- lu_session(require_blq_rules = TRUE, require_explicit_units = TRUE)
  r <- lu_resp()
  out <- .opnca_route_analysis_calculate(lu_req(), r, lu_body[setdiff(names(lu_body), c("blq_predose", "blq_postdose", "blq_terminal"))], 4242L, s$env)
  expect_identical(out$error$code, "BLQ_RULES_REQUIRED")
  expect_match(out$error$message, "BLQ rules and unit labels.*Not set: blq_predose, blq_postdose, blq_terminal, units")
})

test_that("a session without the requirement behaves as before: a request without units runs on the defaults", {
  s <- lu_session()
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, s$env)
  expect_true(out$ok)
  expect_identical(out$data$results$unit[out$data$results$metric == "cmax"][1], "ng/mL")
})

# ---- Record and save --------------------------------------------------------------------

test_that("a save records the preset labels and their source everywhere the labels appear", {
  s <- lu_session(mapping = list(units = ug))
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, s$env)
  saved <- lu_save(s, out$data$config_id)
  expect_true(saved$ok)
  # the save response
  expect_identical(saved$data$effective_settings$units$concentration, "ug/L")
  expect_identical(saved$data$effective_settings$units_source, "preset")
  # the record, next to the labels
  rec <- jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))
  expect_identical(rec$effective_settings$units$concentration, "ug/L")
  expect_identical(rec$effective_settings$units$time, "min")
  expect_identical(rec$effective_settings$units$dose, "ug")
  expect_identical(rec$effective_settings$units_source, "preset")
  expect_identical(match("units_source", names(rec$effective_settings)), match("units", names(rec$effective_settings)) + 1L)
  # the script states the labels, and the source never leaks into the call
  script <- paste(readLines(file.path(s$run, "analysis.R")), collapse = "\n")
  expect_match(script, 'units = opnca_units(concentration = "ug/L", time = "min", dose = "ug")', fixed = TRUE)
  expect_no_match(script, "units_source")
  # the wide table headers and the manifest's column units
  wide <- utils::read.csv(file.path(s$run, "results", "opnca-parameters-wide.csv"), check.names = FALSE)
  expect_true(any(grepl("ug/L", names(wide), fixed = TRUE)))
  expect_false(any(grepl("ng/mL", names(wide), fixed = TRUE)))
  art <- jsonlite::fromJSON(file.path(s$run, "artifacts.json"), simplifyVector = FALSE)
  wide_entry <- Filter(function(a) identical(a$id, "opnca-parameters-wide"), art$artifacts)[[1L]]
  units <- vapply(wide_entry$columns, function(cl) cl$unit %||% "", "")
  expect_true("ug/L" %in% units)
  expect_false("ng/mL" %in% units)
})

test_that("a labelled run changes only the labels: values and the plan hash match the defaults", {
  d <- lu_data()
  default <- .opnca_app_run_calculate_full(d, lu_body)
  s <- lu_session(mapping = list(units = ug))
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, s$env)
  expect_identical(out$data$results$value, default$results$value)
  expect_identical(
    s$env$last_result$fit$provenance$plan_hash %||% s$env$last_result$fit$plan_hash,
    default$fit$provenance$plan_hash %||% default$fit$plan_hash
  )
})

test_that("the source is page or default when the launcher declared nothing", {
  s <- lu_session()
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), c(lu_body, list(units = ug)), 4242L, s$env)
  expect_true(lu_save(s, out$data$config_id)$ok)
  expect_identical(jsonlite::fromJSON(file.path(s$run, "analysis-record.json"))$effective_settings$units_source, "page")

  d <- lu_session()
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), lu_body, 4242L, d$env)
  saved <- lu_save(d, out$data$config_id)
  expect_identical(saved$data$effective_settings$units_source, "default")
  expect_identical(jsonlite::fromJSON(file.path(d$run, "analysis-record.json"))$effective_settings$units_source, "default")
})

test_that("a save is refused while a required-units session holds a run on the implicit defaults", {
  s <- lu_session(require_explicit_units = TRUE)
  out <- .opnca_route_analysis_calculate(lu_req(), lu_resp(), c(lu_body, list(units = ug)), 4242L, s$env)
  expect_true(out$ok)
  # not reachable through the routes (calculate refuses first); the save checks it too
  s$env$last_result$units_source <- "default"
  r <- lu_resp()
  refused <- .opnca_route_export_save(
    lu_req(), r, list(config_id = out$data$config_id, figure_names = list(), figure_formats = list(), figure_data = list()),
    4242L, s$env
  )
  expect_identical(r$status, 400L)
  expect_identical(refused$error$code, "UNITS_REQUIRED")
  s$env$last_result$units_source <- "page"
  expect_true(lu_save(s, out$data$config_id)$ok)
})
