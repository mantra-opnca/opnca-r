# ADaM-style tables keep predose, BLQ/missing and excluded rows for traceability
# (opnca-r#60). These tests pin how opnca_fim() and the NCA-based helpers resolve
# each row's state before anything is fitted. The fixture is generated here from
# the cases the issue lists, not copied from another package:
#   SUBJ-1  excluded earliest (predose) row with a blank dose, route and concentration
#   SUBJ-2  a BLQ result with a blank concentration, and its own LLOQ (0.5)
#   SUBJ-3  a quantifiable predose sample at -0.25 h that is retained
#   TA-008  excluded entirely, no dose, no route (the undosed subject)

fim_adam_fixture <- function() {
  times <- c(0.5, 1, 2, 4, 8, 12)
  rows <- list()
  add <- function(id, t, conc, dose = 100, route = "oral", excl = FALSE, blq = FALSE,
                  miss = FALSE, lloq = 0.2) {
    rows[[length(rows) + 1L]] <<- data.frame(
      USUBJID = id, ACTUAL_TIME = t, CONC = conc, DOSE = dose, ROUTE = route,
      EXCL = excl, BLQ = blq, MISS = miss, LLOQ = lloq, stringsAsFactors = FALSE
    )
  }
  for (s in 1:7) {
    id <- sprintf("SUBJ-%d", s)
    ka <- 1.8 + 0.1 * s
    ke <- 0.15 + 0.01 * s
    v <- 0.9 + 0.05 * s
    conc <- (100 / v) * (ka / (ka - ke)) * (exp(-ke * times) - exp(-ka * times))
    if (s == 1) add(id, -0.25, NA_real_, dose = NA_real_, route = "", excl = TRUE)
    if (s == 3) add(id, -0.25, 0.3)
    for (i in seq_along(times)) {
      if (s == 2 && times[i] == 12) {
        add(id, times[i], NA_real_, blq = TRUE, lloq = 0.5)
      } else {
        add(id, times[i], conc[i], lloq = if (s == 2) 0.5 else 0.2)
      }
    }
  }
  for (t in c(0, 1, 2)) {
    add("TA-008", t, NA_real_, dose = NA_real_, route = "", excl = TRUE)
  }
  do.call(rbind, rows)
}

fim_fit <- function(data, ..., mode = "cohort") {
  opnca_fim(
    data, mode = mode, target_model = "1-comp-oral", max_iterations = 8L,
    lloq = "LLOQ", excluded = "EXCL", blq = "BLQ", missing = "MISS", ...
  )
}

test_that("cohort FIM fits the eligible post-dose observations and accounts for every row", {
  d <- fim_adam_fixture()
  res <- fim_fit(d)
  expect_s3_class(res, "opnca_fim")
  acc <- res$observation_accounting
  expect_setequal(acc$profile_id, c(sprintf("SUBJ-%d", 1:7), "TA-008"))
  expect_equal(res$subject_count, 7L)

  row <- function(id) acc[acc$profile_id == id, ]
  expect_equal(row("SUBJ-1")$excluded, 1L)           # the excluded predose row
  expect_equal(row("SUBJ-1")$retained, 6L)
  expect_equal(row("SUBJ-3")$predose, 1L)            # retained predose: omitted, counted
  expect_equal(row("SUBJ-3")$retained, 6L)
  expect_equal(row("SUBJ-2")$blq, 1L)                # kept as a censored observation
  expect_equal(row("SUBJ-2")$retained, 6L)
  expect_equal(row("TA-008")$status, "skipped")
  expect_match(row("TA-008")$reason, "^ALL_EXCLUDED")
  expect_identical(res$skipped_profiles$profile_id, "TA-008")
  expect_true(all(acc$status[acc$profile_id != "TA-008"] == "fit"))
})

test_that("a retained profile fits exactly as if its excluded and predose rows were removed", {
  d <- fim_adam_fixture()
  removed <- d[!(d$EXCL %in% TRUE) & !(d$USUBJID == "SUBJ-3" & d$ACTUAL_TIME < 0), ]
  for (id in c("SUBJ-1", "SUBJ-3")) {
    with_rows <- fim_fit(d, mode = "profile", profile_id = id)
    clean <- fim_fit(removed, mode = "profile", profile_id = id)
    expect_equal(with_rows$profile_id, id)
    expect_equal(with_rows$parameter_estimates, clean$parameter_estimates, tolerance = 1e-8)
    expect_equal(with_rows$ranked_candidates$aic, clean$ranked_candidates$aic, tolerance = 1e-8)
    expect_equal(with_rows$observed, clean$observed)
  }
  # The negative predose time is not moved to 0 and never reaches the fit.
  expect_true(all(fim_fit(d, mode = "profile", profile_id = "SUBJ-3")$observed$time > 0))
})

test_that("a fully excluded subject changes no cohort estimate, count or denominator", {
  d <- fim_adam_fixture()
  without_ta008 <- d[d$USUBJID != "TA-008", ]
  a <- fim_fit(d)
  b <- fim_fit(without_ta008)
  expect_equal(a$subject_count, b$subject_count)
  expect_equal(a$cohort_parameters, b$cohort_parameters, tolerance = 1e-8)
  expect_equal(a$candidate_support, b$candidate_support, tolerance = 1e-8)
  expect_equal(a$subject_winners, b$subject_winners, tolerance = 1e-8)
})

test_that("an excluded earliest row with a blank dose or route blocks nothing; retained conflicts fail", {
  d <- fim_adam_fixture()
  expect_no_error(fim_fit(d, mode = "profile", profile_id = "SUBJ-1"))
  # Without the mask the same rows are retained, so the blank route is refused up front.
  expect_error(
    opnca_fim(d, mode = "profile", profile_id = "SUBJ-1", target_model = "1-comp-oral"),
    "SUBJ-1|route", ignore.case = TRUE
  )

  conflict <- d
  conflict$DOSE[conflict$USUBJID == "SUBJ-4" & conflict$ACTUAL_TIME == 4] <- 150
  expect_error(fim_fit(conflict), "SUBJ-4.*conflicting doses|conflicting doses.*SUBJ-4")

  # A profile whose first retained row has no dose is refused, not filled in.
  no_dose <- d
  no_dose$DOSE[no_dose$USUBJID == "SUBJ-5"] <- NA
  expect_error(fim_fit(no_dose), "SUBJ-5.*missing or non-positive dose")
  # A blank dose on a later retained row states nothing (the first retained row's value is
  # the profile's), as it always has everywhere in the package.
  later_blank <- d
  later_blank$DOSE[later_blank$USUBJID == "SUBJ-5" & later_blank$ACTUAL_TIME == 4] <- NA
  expect_no_error(fim_fit(later_blank))

  # The same disagreement on an EXCLUDED row is irrelevant.
  harmless <- d
  harmless$DOSE[harmless$USUBJID == "SUBJ-1" & harmless$ACTUAL_TIME < 0] <- 999
  expect_no_error(fim_fit(harmless, mode = "profile", profile_id = "SUBJ-1"))
})

test_that("predose, BLQ and LLOQ policies are explicit", {
  d <- fim_adam_fixture()
  expect_error(fim_fit(d, predose = "error"), "SUBJ-3.*predose")

  # No LLOQ column and no inference from a flagged BLQ row: it is an error, not LLOQ/2.
  expect_error(
    opnca_fim(
      d, mode = "profile", profile_id = "SUBJ-2", target_model = "1-comp-oral",
      excluded = "EXCL", blq = "BLQ", missing = "MISS"
    ),
    "SUBJ-2.*BLQ.*LLOQ"
  )

  mixed <- d
  mixed$LLOQ[mixed$USUBJID == "SUBJ-4" & mixed$ACTUAL_TIME == 12] <- 0.9
  expect_error(fim_fit(mixed), "SUBJ-4.*more than one LLOQ")

  expect_error(
    fim_fit(d, error_model = "additive", sigma_add = 0.1),
    "SUBJ-2.*BLQ.*lognormal"
  )
  # Different profiles may carry different LLOQs (SUBJ-2 is 0.5, the rest 0.2).
  expect_no_error(fim_fit(d))
})

test_that("a selected profile that cannot be fitted says why and never fits another subject", {
  d <- fim_adam_fixture()
  expect_error(
    fim_fit(d, mode = "profile", profile_id = "TA-008"),
    "ALL_EXCLUDED.*no other profile was fitted"
  )
  expect_error(fim_fit(d, mode = "profile", profile_id = "NOPE"), "not in the data")
  # The default is the first profile in the data, and if that one is unusable the call
  # stops instead of moving on to the next.
  leading <- rbind(d[d$USUBJID == "TA-008", ], d[d$USUBJID != "TA-008", ])
  expect_error(fim_fit(leading, mode = "profile"), "TA-008.*cannot be fitted")
  expect_equal(fim_fit(leading, mode = "initial_estimates", profile_id = "SUBJ-4")$mode, "initial_estimates")
  # Nothing eligible at all: a precise message, not a numerical error.
  only_excluded <- d[d$USUBJID == "TA-008", ]
  expect_error(fim_fit(only_excluded), "no profile is eligible")
})

test_that("state columns must be columns, and NA flags are refused by row", {
  d <- fim_adam_fixture()
  expect_error(opnca_fim(d, excluded = "NOT_A_COLUMN"), "must be the name of a column")
  d$EXCL[5] <- NA
  expect_error(fim_fit(d), "excluded contains NA at row 5")
})

test_that("NCA and the screening helpers resolve metadata from retained rows", {
  d <- fim_adam_fixture()
  clean <- d[!(d$EXCL %in% TRUE), ]

  # opnca(): the excluded blank-route predose row and the undosed subject no longer block.
  res <- as.data.frame(opnca(d, route = "ROUTE", excluded = "EXCL", lloq = "LLOQ", blq = "BLQ", missing = "MISS"))
  ref <- as.data.frame(opnca(clean, route = "ROUTE", lloq = "LLOQ", blq = "BLQ", missing = "MISS"))
  subj1 <- function(x) x[x$profile_id == "SUBJ-1", c("metric", "estimand", "value", "status")]
  expect_true(all(subj1(res)$status == "ok"))
  expect_equal(subj1(res), subj1(ref), ignore_attr = TRUE)
  ta008 <- res[res$profile_id == "TA-008", ]
  expect_true(nrow(ta008) > 0L)
  expect_true(all(ta008$status == "insufficient_data"))
  expect_true(all(is.na(ta008$value)))
  expect_true(all(grepl("no_quantifiable_observation", ta008$flags)))

  # Without the mask the blank route on a retained row is still refused.
  expect_error(opnca(d, route = "ROUTE"), "route|dose", ignore.case = TRUE)

  # Outliers and morphometry accept the same table; the undosed subject is not screened.
  expect_no_error(suppressMessages(screen_outliers(d, route = "ROUTE", excluded_col = "EXCL", blq_col = "BLQ", missing_col = "MISS", lloq_col = "LLOQ")))
  expect_no_error(suppressMessages(opnca_morphometry(d, route = "ROUTE", excluded = "EXCL", blq = "BLQ", missing = "MISS", lloq = "LLOQ")))
})

test_that("bioequivalence: excluded rows never define a period, and an excluded profile is listed", {
  d <- read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
  d$EXCL <- FALSE
  base <- opnca_bioequivalence(d, design = "2x2")
  expect_identical(base$excluded_profiles, character(0))

  # An excluded predose row with a blank dose and route, labelled with the WRONG treatment,
  # comes first in the file: it must not become that period's treatment.
  extra <- d[d$USUBJID == "be-01" & d$PERIOD == 1 & d$ACTUAL_TIME == 0, ]
  extra$ACTUAL_TIME <- -0.5
  extra[c("CONC", "DOSE")] <- NA
  extra$ROUTE <- ""
  extra$TREATMENT <- "T"
  extra$EXCL <- TRUE
  res <- opnca_bioequivalence(rbind(extra, d), design = "2x2", excluded = "EXCL")
  expect_equal(res$summaries, base$summaries)

  # A subject excluded entirely (undosed, no route) is left out and listed.
  ghost <- d[d$USUBJID == "be-02" & d$PERIOD == 1, ]
  ghost$USUBJID <- "be-ghost"
  ghost[c("CONC", "DOSE")] <- NA
  ghost$ROUTE <- ""
  ghost$EXCL <- TRUE
  res <- opnca_bioequivalence(rbind(d, ghost), design = "2x2", excluded = "EXCL")
  expect_equal(res$summaries, base$summaries)
  expect_length(res$excluded_profiles, 1L)
  expect_match(res$excluded_profiles, "ghost")
})
