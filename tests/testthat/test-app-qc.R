# .opnca_app_qc() backs the Data view's "Data checks" card.

qc_codes <- function(result) vapply(result$findings, function(f) f$code, character(1))
qc_severity <- function(result, code) {
  hit <- Filter(function(f) identical(f$code, code), result$findings)
  if (length(hit)) hit[[1]]$severity else NA_character_
}

clean <- function() {
  data.frame(
    USUBJID = rep(c("A", "B"), each = 5),
    ACTUAL_TIME = rep(c(0, 1, 2, 4, 8), 2),
    CONC = c(0, 10, 6, 3, 1, 0, 12, 7, 3.5, 1.2),
    DOSE = 100, ROUTE = "extravascular",
    stringsAsFactors = FALSE
  )
}

qc <- function(data, ...) {
  .opnca_app_qc(data, "USUBJID", "ACTUAL_TIME", "CONC", "DOSE", "ROUTE", ...)
}

test_that("a clean dataset has no findings and a correct summary", {
  result <- qc(clean())
  expect_length(result$findings, 0L)
  expect_identical(result$summary$n_subjects, 2L)
  expect_identical(result$summary$n_rows, 10L)
  expect_equal(result$summary$obs_min, 5)
  expect_equal(result$summary$obs_median, 5)
  expect_equal(result$summary$time_max, 8)
})

test_that("blocking problems are errors", {
  d <- clean()
  d$ACTUAL_TIME <- as.character(d$ACTUAL_TIME)
  d$ACTUAL_TIME[2] <- "08:30"
  expect_identical(qc_severity(qc(d), "time_not_numeric"), "error")

  d <- clean()
  d$CONC[3] <- -1
  expect_identical(qc_severity(qc(d), "conc_negative"), "error")

  d <- clean()
  d$ACTUAL_TIME[4] <- NA
  expect_identical(qc_severity(qc(d), "time_missing"), "error")
})

test_that("recoverable problems are warnings that name the profiles", {
  d <- clean()
  d$CONC <- as.character(d$CONC)
  d$CONC[2] <- "BLQ"
  r <- qc(d)
  expect_identical(qc_severity(r, "conc_not_numeric"), "warning")

  d <- clean()
  d$CONC[d$USUBJID == "B"] <- c(0, 0, 0, 5, 0)
  r <- qc(d)
  expect_identical(qc_severity(r, "too_few_points"), "warning")
  finding <- Filter(function(f) identical(f$code, "too_few_points"), r$findings)[[1]]
  expect_identical(finding$profiles, "B")
  expect_match(finding$message, "B")

  d <- clean()
  d$CONC[d$USUBJID == "A"] <- 0
  expect_identical(qc_severity(qc(d), "no_positive_conc"), "warning")

  d <- clean()
  d$ACTUAL_TIME[3] <- d$ACTUAL_TIME[2]
  expect_identical(qc_severity(qc(d), "duplicate_times"), "warning")

  d <- clean()
  d$DOSE[2] <- 200
  expect_identical(qc_severity(qc(d), "dose_varies"), "warning")

  d <- clean()
  d$DOSE[1] <- NA
  expect_identical(qc_severity(qc(d), "dose_invalid"), "warning")
})

test_that("unsorted times, excluded rows and single profiles are informational", {
  d <- clean()
  d <- d[c(2, 1, 3:10), ]
  expect_identical(qc_severity(qc(d), "time_not_sorted"), "info")

  d <- clean()
  d$OPNCA_EXCLUDED <- c(TRUE, rep(FALSE, 9))
  expect_identical(qc_severity(qc(d, excluded = "OPNCA_EXCLUDED"), "rows_excluded"), "info")

  expect_identical(qc_severity(qc(clean()[1:5, ]), "single_profile"), "info")
})

test_that("the median helper matches base for odd and even lengths", {
  expect_equal(.opnca_app_median(c(3, 1, 2)), 2)
  expect_equal(.opnca_app_median(c(4, 1, 2, 3)), 2.5)
})

test_that("sparse designs are called out once, and terminal-capable profiles are counted", {
  sparse <- data.frame(
    USUBJID = rep(c("A", "B"), each = 2), ACTUAL_TIME = rep(c(1, 4), 2),
    CONC = c(10, 3, 12, 4), DOSE = 100, ROUTE = "extravascular", stringsAsFactors = FALSE
  )
  r <- qc(sparse)
  expect_identical(qc_severity(r, "sparse_sampling"), "info")
  expect_equal(r$summary$n_terminal_capable, 0)

  r2 <- qc(clean())
  expect_identical(qc_severity(r2, "sparse_sampling"), NA_character_)
  expect_equal(r2$summary$n_terminal_capable, 2)
})
