# The app's grouping columns (opnca-r#21): calculate results and summary, the
# data checks, and the calculate route.

grouped_app_data <- function() {
  read.csv(system.file("extdata", "grouped_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}

app_request <- function(query = list()) {
  list(get_header = function(name) list(Host = "127.0.0.1:4242")[[name]], query = query)
}

app_env <- function(data) {
  env <- new.env(parent = emptyenv())
  env$data <- data
  env
}

test_that("calculate returns grouping columns after profile_id and the package's grouped summary", {
  d <- grouped_app_data()
  full <- .opnca_app_run_calculate_full(d, list(group_by = list("COHORT", "ARM"), metrics = list("cmax", "auclast")))
  expect_identical(names(full$results), c("profile_id", "COHORT", "ARM", "metric", "estimand", "value", "unit", "status"))
  expect_identical(full$group_by, c("COHORT", "ARM"))
  # The summary is summary.opnca_fit() on the same call, as a plain data frame.
  fit <- opnca(d, group_by = c("COHORT", "ARM"), metrics = c("cmax", "auclast"))
  expect_equal(full$summary, as.data.frame(structure(summary(fit), class = "data.frame")))
  expect_identical(names(full$summary)[1:3], c("COHORT", "ARM", "metric"))
  expect_equal(sum(full$summary$n_profiles[full$summary$metric == "cmax"]), 12L)

  # The compatibility helper keeps its shape, plus the grouping columns.
  expect_identical(names(.opnca_app_run_calculate(d, list(metrics = list("cmax")))),
                   c("profile_id", "metric", "estimand", "value", "unit", "status"))
  plain <- .opnca_app_run_calculate_full(d, list(metrics = list("cmax")))
  expect_identical(plain$group_by, character(0))
  expect_equal(plain$summary$n_profiles, 12L)
})

test_that("calculate rejects an unknown grouping column and a value that varies within a profile", {
  d <- grouped_app_data()
  expect_error(.opnca_app_run_calculate_full(d, list(group_by = list("SITE"))), "Column\\(s\\) not found")
  d$ARM[2] <- "B"
  expect_error(.opnca_app_run_calculate_full(d, list(group_by = list("ARM"))), "not constant within profile")
})

test_that("the calculate route returns results, summary and the grouping columns", {
  response <- new.env(parent = emptyenv())
  result <- .opnca_route_analysis_calculate(
    app_request(), response, list(group_by = list("DOSE"), metrics = list("cmax")), 4242L, app_env(grouped_app_data())
  )
  expect_true(result$ok)
  expect_identical(as.character(result$data$group_by), "DOSE")
  expect_identical(result$data$summary$DOSE, c("10", "20", "40"))
  expect_identical(result$data$summary$n_profiles, c(6L, 3L, 3L))
  expect_true("DOSE" %in% names(result$data$results))

  response2 <- new.env(parent = emptyenv())
  bad <- .opnca_route_analysis_calculate(
    app_request(), response2, list(group_by = list("NOPE")), 4242L, app_env(grouped_app_data())
  )
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)
})

test_that("data checks flag a grouping value that varies within a profile and missing values", {
  d <- grouped_app_data()
  d$ARM[2] <- "B"
  d$COHORT[d$USUBJID == "S12"] <- NA
  d$DOSE_TEXT <- ifelse(d$DOSE == 10, "10.0", as.character(d$DOSE))
  d$DOSE_TEXT[1] <- "10"
  qc <- .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = c("ARM", "COHORT", "DOSE_TEXT"))
  hit <- function(code) Filter(function(f) identical(f$code, code), qc$findings)
  inconsistent <- hit("group_inconsistent")
  expect_length(inconsistent, 1L)
  expect_identical(inconsistent[[1]]$severity, "error")
  expect_identical(inconsistent[[1]]$profiles, "S01")
  missing <- hit("group_missing")
  expect_length(missing, 1L)
  expect_identical(missing[[1]]$severity, "warning")
  expect_identical(missing[[1]]$profiles, "S12")

  # "10" and "10.0" are one value, as in opnca(group_by = ).
  ok <- .opnca_app_qc(grouped_app_data(), "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = "COHORT")
  expect_false(any(grepl("^group_", vapply(ok$findings, function(f) f$code, character(1)))))

  d2 <- grouped_app_data()
  d2$metric <- d2$ARM
  bad <- .opnca_app_qc(d2, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", group_by = "metric")
  expect_true(any(vapply(bad$findings, function(f) identical(f$code, "group_invalid"), logical(1))))
})

test_that("the data-check route reads comma-separated grouping columns", {
  response <- new.env(parent = emptyenv())
  d <- grouped_app_data()
  d$ARM[2] <- "B"
  result <- .opnca_route_dataset_qc(app_request(list(group_by = "COHORT,ARM")), response, 4242L, app_env(d))
  expect_true(result$ok)
  codes <- vapply(result$data$findings, function(f) f$code, character(1))
  expect_true("group_inconsistent" %in% codes)

  response2 <- new.env(parent = emptyenv())
  bad <- .opnca_route_dataset_qc(app_request(list(group_by = "COHORT,SITE")), response2, 4242L, app_env(d))
  expect_false(bad$ok)
  expect_identical(response2$status, 400L)
})

# --- Grouping views (opnca-r#37) -------------------------------------------------

view_def <- function(kind, columns = character(0), label = NULL, id = NULL) {
  id <- id %||% .opnca_app_view_id(kind, columns)
  list(id = id, label = label %||% (if (kind == "none") "None" else if (kind == "dose") "Dose" else if (kind == "route") "Route" else paste(columns, collapse = " × ")),
       kind = kind, columns = as.list(columns))
}

views_body <- function(extras = character(0), views, default = NULL, ...) {
  c(list(
    grouping = list(schema_version = 1L, columns = as.list(extras), views = views, default_view = default),
    metrics = list("cmax", "auclast")
  ), list(...))
}

test_that("independent views come from one opnca() call, each equal to summary(fit, by = )", {
  d <- grouped_app_data()
  calls <- 0L
  real <- opnca
  counted <- function(...) {
    calls <<- calls + 1L
    real(...)
  }
  formals(counted) <- formals(real)
  body(counted) <- quote({
    calls <<- calls + 1L
    real(data, id = id, time = time, concentration = concentration, dose = dose, route = route,
         excluded = excluded, tau = tau, metrics = metrics, engine = engine, model = model,
         terminal = terminal, group_by = group_by, lloq = lloq, nominal_time = nominal_time,
         infusion_duration = infusion_duration, blq = blq, missing = missing,
         blq_predose = blq_predose, blq_postdose = blq_postdose, blq_terminal = blq_terminal)
  })
  environment(counted) <- environment()
  testthat::local_mocked_bindings(opnca = counted)
  body <- views_body(
    extras = c("ARM", "COHORT"),
    views = list(
      view_def("none"), view_def("dose", "DOSE"), view_def("route", "ROUTE"),
      view_def("column", "ARM"), view_def("column", "COHORT"),
      view_def("combination", c("ARM", "DOSE"), "ARM x DOSE"),
      view_def("combination", c("COHORT", "ROUTE"), "COHORT x ROUTE")
    ),
    default = "dose"
  )
  full <- .opnca_app_run_calculate_full(d, body)
  expect_identical(calls, 1L)
  # The union, in first-appearance order across the usable views.
  expect_identical(full$group_by, c("DOSE", "ROUTE", "ARM", "COHORT"))
  expect_identical(names(full$results)[1:5], c("profile_id", "DOSE", "ROUTE", "ARM", "COHORT"))
  expect_identical(
    vapply(full$plan$views, function(v) v$id, character(1)),
    c("none", "dose", "route", "col:ARM", "col:COHORT", "combo:ARM+DOSE", "combo:COHORT+ROUTE")
  )
  expect_true(all(vapply(full$plan$views, function(v) v$status, character(1)) == "ok"))
  expect_identical(full$plan$default, "dose")

  fit <- real(d, group_by = c("DOSE", "ROUTE", "ARM", "COHORT"), metrics = c("cmax", "auclast"))
  for (v in full$plan$views) {
    expected <- as.data.frame(structure(summary(fit, by = unlist(v$columns)), class = "data.frame"))
    expect_equal(full$summaries[[v$id]], expected, ignore_attr = TRUE)
  }
  # The default view's rows are the compatibility `summary`.
  expect_equal(full$summary, full$summaries[["dose"]])
  # The none view is the single all-profiles row; Dose keeps its own groups.
  expect_identical(full$summaries[["none"]]$n_profiles[full$summaries[["none"]]$metric == "cmax"], 12L)
  expect_identical(full$summaries[["dose"]]$DOSE[full$summaries[["dose"]]$metric == "cmax"], c("10", "20", "40"))
  # Selecting ARM never removes Dose and never implies ARM x DOSE.
  expect_false("DOSE" %in% names(full$summaries[["col:ARM"]]))
})

test_that("zero and one extra column work", {
  d <- grouped_app_data()
  zero <- .opnca_app_run_calculate_full(d, views_body(views = list(view_def("dose", "DOSE")), default = "dose"))
  expect_identical(zero$group_by, "DOSE")
  expect_identical(names(zero$summaries), c("none", "dose"))
  one <- .opnca_app_run_calculate_full(d, views_body("ARM", list(view_def("column", "ARM"))))
  expect_identical(one$group_by, "ARM")
  expect_identical(one$plan$default, "none")
  none_only <- .opnca_app_run_calculate_full(d, views_body(views = list()))
  expect_identical(none_only$group_by, character(0))
  expect_identical(names(none_only$results), c("profile_id", "metric", "estimand", "value", "unit", "status"))
})

test_that("view selection never changes per-profile values or provenance hashes", {
  d <- grouped_app_data()
  base <- views_body("ARM", list(view_def("column", "ARM")), default = "col:ARM")
  other <- views_body("ARM", list(view_def("column", "ARM")), default = "none")
  a <- .opnca_app_run_calculate_full(d, base)
  b <- .opnca_app_run_calculate_full(d, other)
  expect_identical(a$results, b$results)
  expect_identical(as.data.frame(a$fit)$provenance_hash %||% NULL, as.data.frame(b$fit)$provenance_hash %||% NULL)
  expect_identical(a$summaries, b$summaries)
  plain <- .opnca_app_run_calculate_full(d, list(group_by = list("ARM"), metrics = list("cmax", "auclast")))
  expect_equal(a$results$value, plain$results$value)
})

test_that("a view whose Dose or Route varies within a profile is disabled with a reason", {
  d <- grouped_app_data()
  d$DOSE[2] <- 99
  body <- views_body(
    "ARM",
    list(view_def("dose", "DOSE"), view_def("column", "ARM"), view_def("combination", c("ARM", "DOSE"), "ARM x DOSE")),
    default = "dose"
  )
  full <- .opnca_app_run_calculate_full(d, body)
  status <- stats::setNames(vapply(full$plan$views, function(v) v$status, character(1)), vapply(full$plan$views, function(v) v$id, character(1)))
  expect_identical(status[["dose"]], "disabled")
  expect_identical(status[["combo:ARM+DOSE"]], "disabled")
  expect_identical(status[["col:ARM"]], "ok")
  expect_match(full$plan$views[[2]]$reason, "DOSE")
  expect_identical(full$group_by, "ARM")
  expect_identical(full$plan$default, "none")
  expect_identical(full$plan$fallback$requested, "dose")
  expect_null(full$summaries[["dose"]])
})

test_that("a declared extra that varies within a profile stays a hard error", {
  d <- grouped_app_data()
  d$ARM[2] <- "B"
  expect_error(
    .opnca_app_run_calculate_full(d, views_body("ARM", list(view_def("column", "ARM")))),
    "not constant within profile"
  )
  response <- new.env(parent = emptyenv())
  bad <- .opnca_route_analysis_calculate(
    app_request(), response, views_body("ARM", list(view_def("column", "ARM"))), 4242L, app_env(d)
  )
  expect_false(bad$ok)
  expect_identical(response$status, 422L)
})

test_that("missing group values are an explicit (missing) group in summaries and profile labels", {
  d <- grouped_app_data()
  d$ARM[d$USUBJID == "S03"] <- ""
  full <- .opnca_app_run_calculate_full(d, views_body("ARM", list(view_def("column", "ARM"))))
  s <- full$summaries[["col:ARM"]]
  expect_true("(missing)" %in% s$ARM)
  expect_false(anyNA(s$ARM))
  expect_identical(full$profile_groups[["col:ARM"]][["S03"]], "(missing)")
  # Every profile label is a summary group and every group has a profile.
  expect_setequal(unique(unlist(full$profile_groups[["col:ARM"]])), unique(s$ARM))
})

test_that("grouping requests are validated", {
  d <- grouped_app_data()
  fails <- function(body, pattern) {
    response <- new.env(parent = emptyenv())
    res <- .opnca_route_analysis_calculate(app_request(), response, body, 4242L, app_env(d))
    expect_false(res$ok)
    expect_identical(response$status, 400L)
    expect_identical(res$error$code, "INVALID_GROUPING")
    expect_match(res$error$message, pattern)
  }
  fails(views_body("SITE", list()), "not found")
  fails(views_body("metric", list()), "reserved")
  fails(views_body("USUBJID", list()), "analysis role")
  fails(views_body("DOSE", list()), "analysis role")
  fails(views_body("ARM", list(view_def("combination", "ARM", "single"))), "at least two")
  fails(views_body("ARM", list(view_def("combination", c("ARM", "ARM"), "twice"))), "repeat")
  fails(views_body("ARM", list(view_def("combination", c("ARM", "COHORT"), "x"))), "not Dose, Route or a declared")
  fails(views_body("ARM", list(view_def("combination", c("ARM", "DOSE"), "Dose"))), "reserved")
  fails(
    views_body("ARM", list(view_def("combination", c("ARM", "DOSE"), "a"), view_def("combination", c("ARM", "DOSE"), "b", id = "other"))),
    "duplicates"
  )
  fails(views_body("ARM", list(view_def("column", "ARM")), default = "nope"), "default_view")
  dup <- view_def("column", "ARM")
  fails(views_body("ARM", list(dup, dup)), "Duplicate")
  versioned <- views_body("ARM", list())
  versioned$grouping$schema_version <- 2L
  fails(versioned, "schema_version")
})

test_that("the calculate route returns views, summaries and profile labels", {
  response <- new.env(parent = emptyenv())
  body <- views_body("ARM", list(view_def("dose", "DOSE"), view_def("column", "ARM")), default = "col:ARM")
  res <- .opnca_route_analysis_calculate(app_request(), response, body, 4242L, app_env(grouped_app_data()))
  expect_true(res$ok)
  expect_identical(res$data$grouping_schema_version, 1L)
  expect_identical(res$data$default_view, "col:ARM")
  expect_identical(as.character(res$data$group_by), c("DOSE", "ARM"))
  expect_setequal(names(res$data$summaries), c("none", "dose", "col:ARM"))
  expect_identical(res$data$views[[2]]$id, "dose")
  expect_identical(res$data$views[[2]]$slug, "dose")
  expect_identical(res$data$views[[2]]$n_groups, 3L)
  expect_true(all(c("S01", "S12") %in% names(res$data$profile_groups[["dose"]])))
})

test_that("a legacy group_by request keeps its full-tuple summary", {
  d <- grouped_app_data()
  full <- .opnca_app_run_calculate_full(d, list(group_by = list("COHORT", "ARM"), metrics = list("cmax")))
  expect_identical(full$plan$default, "legacy")
  expect_identical(names(full$summaries), c("legacy", "none"))
  expect_equal(full$summary, full$summaries[["legacy"]])
})

test_that("data checks report per-column grouping eligibility and disable-able views", {
  d <- grouped_app_data()
  qc <- .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", dose = "DOSE", route = "ROUTE", group_by = c("ARM", "COHORT"))
  el <- qc$grouping$eligibility
  expect_identical(vapply(el, function(e) e$column, character(1)), c("DOSE", "ROUTE", "ARM", "COHORT"))
  expect_identical(vapply(el, function(e) e$role, character(1)), c("dose", "route", "extra", "extra"))
  expect_true(all(vapply(el, function(e) e$eligible, logical(1))))
  expect_identical(el[[1]]$n_levels, 3L)

  d$DOSE[2] <- 99
  d$ROUTE[3] <- "iv"
  qc2 <- .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", dose = "DOSE", route = "ROUTE")
  el2 <- qc2$grouping$eligibility
  expect_false(el2[[1]]$eligible)
  expect_match(el2[[1]]$reason, "changes within")
  expect_false(el2[[2]]$eligible)
  codes <- vapply(qc2$findings, function(f) f$code, character(1))
  expect_true(all(c("dose_varies", "route_varies") %in% codes))
  views <- unlist(lapply(qc2$findings, function(f) f$view))
  expect_true(all(c("dose", "route") %in% views))
})

test_that("views arrive as a data frame when the JSON parser simplifies an array of objects", {
  d <- grouped_app_data()
  json <- paste0(
    '{"schema_version": 1, "columns": ["ARM"], "default_view": "dose", "views": [',
    '{"id": "none", "label": "None", "kind": "none", "columns": []},',
    '{"id": "dose", "label": "Dose", "kind": "dose", "columns": ["DOSE"]},',
    '{"id": "col:ARM", "label": "ARM", "kind": "column", "columns": ["ARM"]},',
    '{"id": "combo:ARM+DOSE", "label": "ARM x DOSE", "kind": "combination", "columns": ["ARM", "DOSE"]}]}'
  )
  grouping <- jsonlite::fromJSON(json, simplifyVector = TRUE)
  expect_true(is.data.frame(grouping$views))
  full <- .opnca_app_run_calculate_full(d, list(grouping = grouping, metrics = list("cmax")))
  expect_identical(names(full$summaries), c("none", "dose", "col:ARM", "combo:ARM+DOSE"))
  expect_identical(full$group_by, c("DOSE", "ARM"))
  # No views at all is the same as only None.
  none <- .opnca_app_run_calculate_full(d, list(grouping = jsonlite::fromJSON('{"schema_version": 1, "columns": [], "views": []}'), metrics = list("cmax")))
  expect_identical(names(none$summaries), "none")
})
