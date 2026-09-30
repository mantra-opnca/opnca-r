# Regenerates inst/extdata/ascending_dose_sample.csv: a synthetic single-
# ascending-dose study, five dose cohorts of six subjects each (30 profiles),
# oral one-compartment kinetics with first-order absorption, lognormal
# between-subject variability and proportional residual error. Clearance falls
# slightly with dose (exponent -0.1), so exposure rises a little more than
# proportionally - the pattern a dose-proportionality check is meant to show.
# Columns follow the demo-CSV convention (USUBJID, ACTUAL_TIME, CONC, DOSE,
# ROUTE) plus a COHORT label. Concentrations are ng/mL, doses mg, times h.
#
# Run from the package root:
#   Rscript data-raw/generate_ascending_dose_demo.R

set.seed(20260930)

doses <- c(10, 25, 50, 100, 200)
per_cohort <- 6L
times <- c(0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 24)

profile <- function(dose, ka, cl, v, time) {
  ke <- cl / v
  # mg/L -> ng/mL
  1000 * dose * ka / (v * (ka - ke)) * (exp(-ke * time) - exp(-ka * time))
}

rows <- list()
for (cohort in seq_along(doses)) {
  dose <- doses[[cohort]]
  for (i in seq_len(per_cohort)) {
    id <- sprintf("SAD-%d%02d", cohort, i)
    ka <- 1.4 * exp(rnorm(1, 0, 0.25))
    cl <- 6 * (dose / 100)^-0.1 * exp(rnorm(1, 0, 0.22))
    v <- 55 * exp(rnorm(1, 0, 0.15))
    conc <- profile(dose, ka, cl, v, times) * exp(rnorm(length(times), 0, 0.08))
    conc[times == 0] <- 0
    rows[[length(rows) + 1L]] <- data.frame(
      USUBJID = id,
      ACTUAL_TIME = times,
      CONC = signif(conc, 4),
      DOSE = dose,
      ROUTE = "extravascular",
      COHORT = paste0(dose, " mg"),
      stringsAsFactors = FALSE
    )
  }
}

out <- do.call(rbind, rows)
write.csv(out, file.path("inst", "extdata", "ascending_dose_sample.csv"), row.names = FALSE, quote = FALSE)
