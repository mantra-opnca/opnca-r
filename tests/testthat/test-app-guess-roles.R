# A launcher-managed session never guesses a column role (opnca-r#57): with guess_roles = FALSE
# the analysis routes refuse a request that omits a role (400 ROLE_REQUIRED naming it) instead of
# defaulting to USUBJID and the like. Without the flag nothing changes.
for (pkg in c("plumber2", "httpuv", "jsonlite", "reqres")) {
  skip_if_not_installed(pkg)
}

gr_req <- function() list(get_header = function(name) if (name == "Host") "127.0.0.1:4242" else NULL, query = list())
gr_resp <- function() new.env(parent = emptyenv())

gr_session <- function(file = "cohort_sample.csv", ...) {
  run <- tempfile("opnca-roles-")
  dir.create(run)
  csv <- file.path(run, "analysis.csv")
  file.copy(system.file("extdata", file, package = "opnca"), csv)
  .opnca_serve_prepare(csv, port = 4242L, ...)$dataset_env
}

roles <- list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE")
rules <- list(blq_predose = "zero", blq_postdose = "exclude", blq_terminal = "exclude")

# ---- the helper ---------------------------------------------------------------------------

test_that("missing roles are empty for a session that guesses, and name what is absent or blank otherwise", {
  strict <- list(guess_roles = FALSE)
  expect_identical(.opnca_app_missing_roles(list(), list(), c("id", "time")), character())
  expect_identical(.opnca_app_missing_roles(NULL, NULL, c("id", "time")), character())
  expect_identical(.opnca_app_missing_roles(list(guess_roles = TRUE), list(), "id"), character())
  expect_identical(.opnca_app_missing_roles(strict, list(), c("id", "time")), c("id", "time"))
  expect_identical(.opnca_app_missing_roles(strict, list(id = "A", time = ""), c("id", "time")), "time")
  expect_identical(.opnca_app_missing_roles(strict, list(id = "A", time = "  "), c("id", "time")), "time")
  expect_identical(.opnca_app_missing_roles(strict, list(id = NA_character_, time = "T"), c("id", "time")), "id")
  expect_identical(.opnca_app_missing_roles(strict, list(id = c("A", "B"), time = "T"), c("id", "time")), "id")
  expect_identical(.opnca_app_missing_roles(strict, list(id = 3, time = "T"), c("id", "time")), "id")
  # a `present` role may be blank (an explicit "none"), but not omitted
  expect_identical(.opnca_app_missing_roles(strict, list(id = "A"), "id", present = "dose"), "dose")
  expect_identical(.opnca_app_missing_roles(strict, list(id = "A", dose = ""), "id", present = "dose"), character())
  expect_identical(.opnca_app_nca_roles_required(strict, roles), character())
  expect_identical(.opnca_app_nca_roles_required(strict, c(roles[1:3], list(dose = ""))), "route")
  env <- .opnca_app_role_required_envelope(c("id", "time"))
  expect_identical(env$error$code, "ROLE_REQUIRED")
  expect_match(env$error$message, "Not set: id, time\\.")
  expect_false(env$ok)
})

test_that("guess_roles reaches the page and defaults to guessing", {
  expect_true(.opnca_app_public_config(list())$guess_roles)
  on <- .opnca_app_public_config(.opnca_serve_prepare(
    system.file("extdata", "cohort_sample.csv", package = "opnca"), port = 4242L, guess_roles = FALSE
  )$config)
  expect_false(on$guess_roles)
})

# ---- the routes ----------------------------------------------------------------------------

test_that("calculate, the terminal fit, outliers, morphometry and FIM refuse an omitted role under guess_roles = FALSE", {
  env <- gr_session(guess_roles = FALSE)
  nca_routes <- list(
    calculate = .opnca_route_analysis_calculate, terminal = .opnca_route_analysis_terminal,
    outliers = .opnca_route_analysis_outliers, morphometry = .opnca_route_analysis_morphometry
  )
  for (name in names(nca_routes)) {
    for (omit in c("id", "time", "concentration", "route", "dose")) {
      body <- c(roles[setdiff(names(roles), omit)], rules, list(metrics = list("cmax")))
      response <- gr_resp()
      out <- nca_routes[[name]](gr_req(), response, body, 4242L, env)
      expect_identical(response$status, 400L, info = paste(name, omit))
      expect_identical(out$error$code, "ROLE_REQUIRED", info = paste(name, omit))
      expect_match(out$error$message, paste0("Not set: ", omit, "\\."), info = paste(name, omit))
    }
    # nothing named at all: every role is listed
    response <- gr_resp()
    out <- nca_routes[[name]](gr_req(), response, list(), 4242L, env)
    expect_identical(out$error$code, "ROLE_REQUIRED", info = name)
    expect_match(out$error$message, "id, time, concentration, route, dose", info = name)
  }
  expect_null(env$last_result)

  # a blank required role is no choice; a blank dose is the explicit "no dose column"
  blank <- gr_resp()
  out <- .opnca_route_analysis_calculate(gr_req(), blank, c(roles[-2], list(time = ""), rules), 4242L, env)
  expect_identical(out$error$code, "ROLE_REQUIRED")
  expect_match(out$error$message, "Not set: time\\.")

  fim <- .opnca_prepare_fim(roles[1:3], env)
  expect_true(isTRUE(fim$failed))
  expect_identical(fim$status, 400L)
  expect_identical(fim$envelope$error$code, "ROLE_REQUIRED")
  expect_false(isTRUE(.opnca_prepare_fim(roles, env)$failed))
})

test_that("a request that names every role runs, with or without a dose column", {
  env <- gr_session(guess_roles = FALSE)
  ok <- .opnca_route_analysis_calculate(gr_req(), gr_resp(), c(roles, rules, list(metrics = list("cmax"))), 4242L, env)
  expect_true(ok$ok)
  terminal <- .opnca_route_analysis_terminal(gr_req(), gr_resp(), c(roles, rules), 4242L, env)
  expect_true(terminal$ok)
  # the outlier screening (also the job's prepare) names the same roles
  expect_false(isTRUE(.opnca_prepare_outliers(c(roles, rules), env)$failed))
  failed <- .opnca_prepare_outliers(c(roles[1:4], rules), env)
  expect_true(isTRUE(failed$failed))
  expect_identical(failed$envelope$error$code, "ROLE_REQUIRED")
  # the same job-start path reports it too
  expect_identical(.opnca_job_registry()$outliers$prepare(roles[1:4], env)$envelope$error$code, "ROLE_REQUIRED")
})

test_that("the role check comes before the BLQ and unit gates and before any default is filled", {
  env <- gr_session(guess_roles = FALSE, require_explicit_settings = TRUE)
  out <- .opnca_route_analysis_calculate(gr_req(), gr_resp(), list(), 4242L, env)
  expect_identical(out$error$code, "ROLE_REQUIRED")
  # once the roles are named, the other gates speak
  out <- .opnca_route_analysis_calculate(gr_req(), gr_resp(), roles, 4242L, env)
  expect_identical(out$error$code, "SETTINGS_REQUIRED")
})

test_that("without guess_roles = FALSE an omitted role still means the default column, as before", {
  env <- gr_session()
  for (route in list(
    .opnca_route_analysis_calculate, .opnca_route_analysis_terminal, .opnca_route_analysis_morphometry
  )) {
    response <- gr_resp()
    out <- route(gr_req(), response, list(metrics = list("cmax")), 4242L, env)
    expect_true(out$ok)
    expect_null(response$status)
  }
  expect_false(isTRUE(.opnca_prepare_outliers(list(), env)$failed))
  expect_false(isTRUE(.opnca_prepare_fim(list(), env)$failed))
})

test_that("dose proportionality refuses an omitted subject, dose or exposure column under guess_roles = FALSE", {
  env <- gr_session("dose_proportionality_sample.csv", guess_roles = FALSE)
  full <- list(subject = "SUBJECT_ID", dose = "DOSE", metric_value = "METRIC_VALUE")
  expect_true(.opnca_route_analysis_dose_proportionality(gr_req(), gr_resp(), full, 4242L, env)$ok)
  for (omit in names(full)) {
    response <- gr_resp()
    out <- .opnca_route_analysis_dose_proportionality(gr_req(), response, full[setdiff(names(full), omit)], 4242L, env)
    expect_identical(response$status, 400L, info = omit)
    expect_identical(out$error$code, "ROLE_REQUIRED", info = omit)
    expect_match(out$error$message, paste0("Not set: ", omit, "\\."))
  }
  blank <- .opnca_route_analysis_dose_proportionality(gr_req(), gr_resp(), utils::modifyList(full, list(subject = "")), 4242L, env)
  expect_identical(blank$error$code, "ROLE_REQUIRED")

  guessing <- gr_session("dose_proportionality_sample.csv")
  expect_true(.opnca_route_analysis_dose_proportionality(gr_req(), gr_resp(), list(), 4242L, guessing)$ok)
})

test_that("bioequivalence and its design refuse an omitted role under guess_roles = FALSE", {
  env <- gr_session("be_2x2_sample.csv", guess_roles = FALSE)
  full <- c(roles, list(period = "PERIOD", treatment = "TREATMENT"))
  design <- gr_resp()
  expect_true(.opnca_route_analysis_bioequivalence_design(gr_req(), design, full, 4242L, env)$ok)
  for (omit in c("id", "period", "treatment")) {
    response <- gr_resp()
    out <- .opnca_route_analysis_bioequivalence_design(gr_req(), response, full[setdiff(names(full), omit)], 4242L, env)
    expect_identical(response$status, 400L, info = omit)
    expect_identical(out$error$code, "ROLE_REQUIRED", info = omit)
    expect_match(out$error$message, paste0("Not set: ", omit, "\\."))
  }
  for (omit in names(full)) {
    response <- gr_resp()
    out <- .opnca_route_analysis_bioequivalence(gr_req(), response, full[setdiff(names(full), omit)], 4242L, env)
    expect_identical(response$status, 400L, info = omit)
    expect_identical(out$error$code, "ROLE_REQUIRED", info = omit)
    expect_match(out$error$message, paste0("Not set: ", omit, "\\."))
  }
  ran <- .opnca_route_analysis_bioequivalence(gr_req(), gr_resp(), full, 4242L, env)
  expect_true(ran$ok)

  # unchanged where roles are guessed: the design route keeps its own MISSING_COLUMN answer, and the
  # analysis defaults omitted columns
  guessing <- gr_session("be_2x2_sample.csv")
  response <- gr_resp()
  out <- .opnca_route_analysis_bioequivalence_design(gr_req(), response, list(), 4242L, guessing)
  expect_identical(out$error$code, "MISSING_COLUMN")
  expect_true(.opnca_route_analysis_bioequivalence(gr_req(), gr_resp(), list(), 4242L, guessing)$ok)
})

# ---- preset period / treatment / sequence ---------------------------------------------------

test_that("a preset may name the study-design columns, validated like the other columns", {
  d <- utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
  ok <- .opnca_app_read_preset_mapping(list(period = "PERIOD", treatment = "TREATMENT"), d)
  expect_identical(ok$period, "PERIOD")
  expect_identical(ok$treatment, "TREATMENT")
  expect_identical(.opnca_app_read_preset_mapping(list(sequence = "PERIOD"), d)$sequence, "PERIOD")
  expect_error(.opnca_app_read_preset_mapping(list(period = "NOPE"), d), "`mapping\\$period` names a column that is not in the data: NOPE")
  expect_error(.opnca_app_read_preset_mapping(list(treatment = c("PERIOD", "TREATMENT")), d), "`mapping\\$treatment` must be a single column name")
  expect_error(.opnca_app_read_preset_mapping(list(sequence = 3), d), "`mapping\\$sequence` must be a single column name")

  # the preset reaches the page, and a grouping column may be one of the design columns
  env <- gr_session("be_2x2_sample.csv", mapping = list(period = "PERIOD", treatment = "TREATMENT"))
  s <- .opnca_serve_prepare(
    system.file("extdata", "be_2x2_sample.csv", package = "opnca"), port = 4242L,
    mapping = list(period = "PERIOD", treatment = "TREATMENT", grouping = list(columns = "TREATMENT"))
  )
  pub <- .opnca_app_public_config(s$config)
  expect_identical(pub$preset_mapping$period, "PERIOD")
  expect_identical(pub$preset_mapping$treatment, "TREATMENT")
  expect_identical(pub$preset_mapping$grouping$columns, "TREATMENT")
})

# ---- defaults evaluate without the package attached --------------------------------------------

test_that("the analysis defaults evaluate in a process that has not attached the package", {
  skip_on_cran() # starts a child Rscript process (opnca-r#12)
  # opnca::opnca_serve() runs without library(opnca); a default that is a call (the bioequivalence
  # `units = opnca_units()`) must not need it (the route answered 500).
  code <- paste(
    'd <- opnca:::.opnca_app_bioequivalence_defaults()',
    'stopifnot(inherits(d$units, "opnca_units"), !any(grepl("^package:opnca$", search())))',
    'stopifnot(is.list(opnca:::.opnca_app_dose_proportionality_defaults()))',
    'stopifnot(is.list(opnca:::.opnca_app_outliers_defaults()))',
    'cat("ok\\n")',
    sep = "; "
  )
  out <- suppressWarnings(system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", "-e", shQuote(code)), stdout = TRUE, stderr = TRUE))
  expect_identical(tail(out, 1L), "ok")
})
