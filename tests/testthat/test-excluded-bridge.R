# An interior observation removed through the `excluded` (or `missing`) mask
# must be bridged exactly like a deleted row under the default policy
# (mantra-opnca/opnca#48): before the core fix, `excluded` silently dropped the
# adjacent interval's area from AUClast/AUCinf.

cohort_with_masks <- function() {
  d <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))
  flag <- d$USUBJID == "cohort-03" & d$ACTUAL_TIME == 4   # an interior point (the peak)
  d$EX <- flag
  d$MS <- flag
  d$LAST <- d$USUBJID == "cohort-03" & d$ACTUAL_TIME == 24
  list(data = d, flag = flag)
}

exposures <- function(x, engine, ...) {
  res <- as.data.frame(opnca(
    x, id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    metrics = c("auclast", "aucinf_obs"), engine = engine, ...
  ))
  res <- res[res$profile_id == "cohort-03", ]
  stats::setNames(res$value, res$metric)
}

for (engine in c("tensor", "reference")) {
  test_that(paste0("an interior excluded point is bridged like a missing point and a deleted row (", engine, ")"), {
    m <- cohort_with_masks()
    deleted <- exposures(m$data[!m$flag, ], engine)
    expect_equal(exposures(m$data, engine, excluded = "EX"), deleted, tolerance = 1e-9)
    expect_equal(exposures(m$data, engine, missing = "MS"), deleted, tolerance = 1e-9)
    # The value the issue reported as correct.
    expect_equal(unname(deleted["auclast"]), 636.4845, tolerance = 1e-6)
    expect_equal(unname(deleted["aucinf_obs"]), 656.1434, tolerance = 1e-6)
  })

  test_that(paste0("exclude-no-bridge still blocks integration across an excluded or missing point (", engine, ")"), {
    m <- cohort_with_masks()
    blocked_x <- exposures(m$data, engine, excluded = "EX", missingness = "exclude-no-bridge")
    blocked_m <- exposures(m$data, engine, missing = "MS", missingness = "exclude-no-bridge")
    expect_equal(blocked_x, blocked_m, tolerance = 1e-9)
    expect_lt(unname(blocked_x["auclast"]), 0.6 * 636.4845)   # the bridged interval's area is not counted
  })

  test_that(paste0("excluding the final observation is the same as deleting it (", engine, ")"), {
    m <- cohort_with_masks()
    expect_equal(
      exposures(m$data, engine, excluded = "LAST"),
      exposures(m$data[!m$data$LAST, ], engine),
      tolerance = 1e-9
    )
  })
}

test_that("the app's calculate route agrees with a deleted row when an interior point is excluded", {
  m <- cohort_with_masks()
  m$data$OPNCA_EXCLUDED <- m$flag
  cfg <- list(
    id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE",
    excluded = "OPNCA_EXCLUDED", metrics = c("auclast")
  )
  rows <- as.data.frame(.opnca_app_run_calculate(m$data, cfg))
  got <- rows$value[rows$profile_id == "cohort-03" & rows$metric == "auclast" &
    (is.na(rows$estimand) | rows$estimand == "observed_only")]
  expect_equal(unname(got[1]), 636.4845, tolerance = 1e-6)
})
