# The administration route is a required column. opnca() checks it up front
# (clear messages) and the Rust parser is the final authority on spellings.

route_data <- function() {
  utils::read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
}

test_that("every accepted route spelling runs, in any case and with separators", {
  base <- route_data()
  for (value in unlist(.opnca_route_values(), use.names = FALSE)) {
    for (variant in c(value, toupper(value), gsub("-", "_", value), gsub("-", " ", value))) {
      d <- base
      d$ROUTE <- variant
      if (grepl("infusion", value)) {
        d$INF_DUR <- 1
        expect_no_error(opnca(d, infusion_duration = "INF_DUR", metrics = "cmax"))
      } else {
        expect_no_error(opnca(d, metrics = "cmax"))
      }
    }
  }
})

test_that("route problems fail up front with the column, the values and the accepted spellings", {
  d <- route_data()
  expect_error(opnca(d, route = NULL), "`route` must be the name of the column", fixed = FALSE)
  expect_error(opnca(d, route = "NOPE"), "route column 'NOPE' not found")
  d$ROUTE <- "intravascular"
  expect_error(opnca(d, metrics = "cmax"), "unrecognised value.*intravascular")
  expect_error(opnca(d, metrics = "cmax"), "iv-bolus")
  expect_error(opnca(d, metrics = "cmax"), "Route\\\" section of \\?opnca")
  d$ROUTE <- ""
  expect_error(opnca(d, metrics = "cmax"), "blank for 1 profile")
  d$ROUTE <- NA_character_
  expect_error(opnca(d, metrics = "cmax"), "blank for 1 profile")
})

test_that("only the route the engine reads (each profile's earliest row) is checked", {
  d <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  later <- d$ACTUAL_TIME > 0
  d$ROUTE[later] <- ""
  expect_no_error(opnca(d, metrics = "cmax"))
  d$ROUTE[d$USUBJID == "cohort-02" & d$ACTUAL_TIME == 0] <- "po?"
  expect_error(opnca(d, metrics = "cmax"), "po\\?.*cohort-02")
})

test_that("the other strict functions check the route too", {
  d <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  d$ROUTE <- "zzz"
  expect_error(validate_engines(d), "unrecognised value")
  expect_error(screen_outliers(d), "unrecognised value")
  expect_error(opnca_morphometry(d, mcmc_draws = 5L, dense_points = 10L), "unrecognised value")
  expect_error(opnca_fim(d, mode = "profile"), "unrecognised value")
  expect_error(opnca_fim(d, route = NULL), "`route` must be")
  be <- utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  be$ROUTE <- "zzz"
  expect_error(opnca_bioequivalence(be), "unrecognised value")
})

test_that("check_data_format() reports route as required, with a usable note", {
  d <- route_data()
  d$ROUTE <- NULL
  report <- check_data_format(d)
  expect_true(any(grepl("Role 'route'.*required", report$issues)))
  expect_true(report$columns$required[report$columns$role == "route"])
  nonmem <- data.frame(ID = 1, TIME = 0, DV = 1, AMT = 10)
  expect_true(any(grepl("needs one: add a column", check_data_format(nonmem)$issues)))
  expect_true(any(grepl("no standard column for it", check_data_format(nonmem)$issues)))
})

test_that("the app's Data checks make a missing or unrecognised route an error", {
  clean <- data.frame(
    USUBJID = rep(c("A", "B"), each = 5), ACTUAL_TIME = rep(c(0, 1, 2, 4, 8), 2),
    CONC = c(0, 10, 6, 3, 1, 0, 12, 7, 3.5, 1.2), DOSE = 100, ROUTE = "Oral", stringsAsFactors = FALSE
  )
  qc <- function(d, route = "ROUTE") .opnca_app_qc(d, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", route)
  sev <- function(r, code) { h <- Filter(function(f) identical(f$code, code), r$findings); if (length(h)) h[[1]]$severity else NA_character_ }
  expect_length(qc(clean)$findings, 0L)

  unmapped <- qc(clean, route = NULL)
  expect_identical(sev(unmapped, "route_unmapped"), "error")
  expect_match(unmapped$findings[[1]]$message, "iv-bolus")

  bad <- clean; bad$ROUTE[1] <- "intravascular"
  r <- qc(bad)
  expect_identical(sev(r, "route_unrecognised"), "error")
  expect_match(Filter(function(f) f$code == "route_unrecognised", r$findings)[[1]]$message, "intravascular")

  blank <- clean; blank$ROUTE[6] <- ""
  expect_identical(sev(qc(blank), "route_missing"), "error")

  # Only each profile's first row counts, as in the engine.
  later <- clean; later$ROUTE[2] <- ""
  expect_length(qc(later)$findings, 0L)
})

test_that("opnca_fim() is as strict as opnca(): no silent extravascular default", {
  d <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  d$ROUTE <- "intravenous"
  expect_error(opnca_fim(d, mode = "profile"), "\"intravenous\".*iv-bolus")
  d$ROUTE <- ""
  expect_error(opnca_fim(d, mode = "profile"), "blank for")
  expect_error(opnca_fim(d, route = "NOPE", mode = "profile"), "not a column of `data`")
})

test_that("opnca_fim() accepts every route spelling opnca() does, as a column or a single value", {
  one <- utils::read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"), stringsAsFactors = FALSE)
  one <- one[one$USUBJID == "cohort-01", ]
  fit_of <- function(...) opnca_fim(one, mode = "profile", max_iterations = 5L, ...)
  reference <- fit_of()
  for (value in c("EV", "Oral", "po", "extravascular")) {
    d <- one
    d$ROUTE <- value
    expect_identical(opnca_fim(d, mode = "profile", max_iterations = 5L)$recommended_structure, reference$recommended_structure)
  }
  expect_identical(fit_of(route = "oral")$recommended_structure, reference$recommended_structure)
})
