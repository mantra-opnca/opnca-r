# IV-bolus profiles whose first sample is after the dose time (opnca#58, opnca-r#15).
# C(t) = 10 exp(-0.2 t), dose 100: AUCinf = 50, CL = 2, Vz = 10.

bolus_data <- function(with_t0 = FALSE) {
  t <- c(0.25, 0.5, 1, 2, 4, 8, 12)
  if (with_t0) t <- c(0, t)
  data.frame(
    USUBJID = "A", ACTUAL_TIME = t, CONC = 10 * exp(-0.2 * t),
    DOSE = 100, ROUTE = "iv-bolus"
  )
}

derived <- c("auclast", "aucinf_obs", "cl", "vz")

res_value <- function(fit, metric) {
  r <- as.data.frame(fit)
  r$value[r$metric == metric]
}

res_flags <- function(fit, metric) {
  r <- as.data.frame(fit)
  r$flags[r$metric == metric]
}

test_that("a missing dose-time sample is back-extrapolated by default and flagged", {
  expect_no_warning(fit <- opnca(bolus_data(), metrics = derived))
  expect_equal(res_value(fit, "aucinf_obs"), 50, tolerance = 1e-9)
  expect_equal(res_value(fit, "cl"), 2, tolerance = 1e-9)
  expect_equal(res_value(fit, "vz"), 10, tolerance = 1e-9)
  for (m in derived) expect_equal(res_flags(fit, m), "c0_back_extrapolated")
  expect_true(all(as.data.frame(fit)$status == "ok"))
})

test_that("an explicit time-0 row gives the same values and no flag", {
  with_t0 <- opnca(bolus_data(with_t0 = TRUE), metrics = derived)
  without <- opnca(bolus_data(), metrics = derived)
  for (m in derived) {
    expect_equal(res_value(with_t0, m), res_value(without, m), tolerance = 1e-9)
    expect_equal(res_flags(with_t0, m), "")
  }
})

test_that("iv_bolus_c0 = 'none' keeps the first-sample start, flags it and warns", {
  expect_warning(
    fit <- opnca(bolus_data(), metrics = derived, iv_bolus_c0 = "none"),
    "leading_area_missing.*A"
  )
  expect_equal(res_value(fit, "aucinf_obs"), 50 * exp(-0.05), tolerance = 1e-9)
  expect_equal(res_value(fit, "cl"), 100 / (50 * exp(-0.05)), tolerance = 1e-9)
  for (m in derived) expect_equal(res_flags(fit, m), "leading_area_missing")
  expect_true(all(as.data.frame(fit)$status == "ok"))
})

test_that("a non-estimable C0 is flagged and warned about, not hidden", {
  d <- bolus_data()
  d$CONC <- c(2, 5, 4, 3, 2, 1.5, 1)  # first pair rises: C0 not estimable
  expect_warning(fit <- opnca(d, metrics = "auclast"), "leading_area_missing")
  expect_equal(res_flags(fit, "auclast"), "leading_area_missing")
})

test_that("cmax and tmax stay observed-only; other routes are untouched", {
  fit <- opnca(bolus_data(), metrics = c("cmax", "tmax"))
  expect_equal(res_value(fit, "cmax"), 10 * exp(-0.05), tolerance = 1e-9)
  expect_equal(res_value(fit, "tmax"), 0.25)
  expect_equal(res_flags(fit, "cmax"), "")

  ev <- bolus_data()
  ev$ROUTE <- "extravascular"
  expect_no_warning(fit_ev <- opnca(ev, metrics = "auclast"))
  expect_equal(res_flags(fit_ev, "auclast"), "")
  expect_equal(res_value(fit_ev, "auclast"), 50 * (exp(-0.05) - exp(-2.4)), tolerance = 1e-9)
})

test_that("both engines agree, and the policy argument is validated", {
  tensor <- opnca(bolus_data(), metrics = derived, engine = "tensor")
  reference <- opnca(bolus_data(), metrics = derived, engine = "reference")
  expect_equal(as.data.frame(tensor)$value, as.data.frame(reference)$value, tolerance = 1e-9)
  expect_equal(as.data.frame(tensor)$flags, as.data.frame(reference)$flags)
  expect_error(opnca(bolus_data(), iv_bolus_c0 = "bogus"), "should be one of")
})

test_that("Indometh (first sample 0.25 h) matches PKNCA run on its own back-extrapolated C0", {
  # Reference: PKNCA 0.12.1 `c0` (method logslope) appended as a time-0 row, then
  # auclast / aucinf.obs with lin-up/log-down; dose is an arbitrary 25 for every subject.
  # PKNCA itself refuses an AUC that starts before the first sample, hence the C0 row.
  auclast <- c(
    2.00989843640473, 3.20288778130665, 3.47439707309252,
    2.74838323133947, 2.39837364783428, 3.29082661570518
  )
  aucinf <- c(
    2.32571354283916, 3.46754305044307, 3.66401877008834,
    2.90207891318838, 2.63576445304917, 3.54540872495061
  )
  d <- as.data.frame(datasets::Indometh)
  data <- data.frame(
    USUBJID = as.character(d$Subject), ACTUAL_TIME = d$time, CONC = d$conc,
    DOSE = 25, ROUTE = "iv-bolus"
  )
  fit <- opnca(data, metrics = c("auclast", "aucinf_obs"))
  r <- as.data.frame(fit)
  ids <- as.character(1:6)
  expect_equal(r$value[r$metric == "auclast"][match(ids, r$profile_id[r$metric == "auclast"])],
    auclast, tolerance = 1e-8)
  expect_equal(r$value[r$metric == "aucinf_obs"][match(ids, r$profile_id[r$metric == "aucinf_obs"])],
    aucinf, tolerance = 1e-8)
  expect_true(all(r$flags == "c0_back_extrapolated"))
})

test_that("BE and outlier screening accept iv_bolus_c0", {
  expect_true("iv_bolus_c0" %in% names(formals(opnca_bioequivalence)))
  expect_true("iv_bolus_c0" %in% names(formals(screen_outliers)))
  d <- utils::read.csv(system.file("extdata", "be_2x2_sample.csv", package = "opnca"))
  skip_if(is.null(d$ROUTE), "fixture has no ROUTE column")
  out <- screen_outliers(d, iv_bolus_c0 = "none")
  expect_s3_class(out, "opnca_outliers")
})
