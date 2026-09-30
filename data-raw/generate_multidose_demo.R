# Regenerates inst/extdata/multidose_sample.csv: a synthetic twice-daily
# (tau = 12 h) oral regimen, 8 subjects, each with a first-dose profile
# (DAY = 1) and a steady-state profile (DAY = 7), 100 mg per dose. Every
# profile is one dosing interval timed from its own dose, which is how opnca()
# reads a dosing interval: pass tau = 12 (or tau = "TAU") to get AUCtau,
# Cavg,ss, fluctuation, swing and peak/trough. The steady-state profile starts
# at the trough, not at zero. One-compartment kinetics, first-order absorption,
# lognormal between-subject variability, proportional residual error.
# Columns: USUBJID (one per profile, SUBJECT-Dn), SUBJECT, DAY, ACTUAL_TIME,
# CONC (ng/mL), DOSE (mg), ROUTE, TAU (h).
#
# Run from the package root:
#   Rscript data-raw/generate_multidose_demo.R

set.seed(20260931)

dose <- 100
tau <- 12
times <- c(0, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 10, 12)
n_subjects <- 8L

rows <- list()
for (i in seq_len(n_subjects)) {
  subject <- sprintf("MD-%02d", i)
  ka <- 1.2 * exp(rnorm(1, 0, 0.25))
  cl <- 5 * exp(rnorm(1, 0, 0.2))
  v <- 50 * exp(rnorm(1, 0, 0.15))
  ke <- cl / v
  scale <- 1000 * dose * ka / (v * (ka - ke))
  first <- scale * (exp(-ke * times) - exp(-ka * times))
  steady <- scale * (exp(-ke * times) / (1 - exp(-ke * tau)) - exp(-ka * times) / (1 - exp(-ka * tau)))
  for (day in c(1L, 7L)) {
    conc <- (if (day == 1L) first else steady) * exp(rnorm(length(times), 0, 0.07))
    if (day == 1L) conc[1] <- 0
    rows[[length(rows) + 1L]] <- data.frame(
      USUBJID = paste0(subject, "-D", day),
      SUBJECT = subject,
      DAY = day,
      ACTUAL_TIME = times,
      CONC = signif(conc, 4),
      DOSE = dose,
      ROUTE = "extravascular",
      TAU = tau,
      stringsAsFactors = FALSE
    )
  }
}

out <- do.call(rbind, rows)
write.csv(out, file.path("inst", "extdata", "multidose_sample.csv"), row.names = FALSE, quote = FALSE)
