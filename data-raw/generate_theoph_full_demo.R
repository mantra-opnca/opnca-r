# Regenerates inst/extdata/theoph_full.csv: all 12 subjects from R's built-in
# datasets::Theoph, reshaped to this app's demo-CSV column convention
# (USUBJID, ACTUAL_TIME, CONC, DOSE, ROUTE). Mirrors the extraction pattern in
# the top-level monorepo's scripts/extract_theoph.R, and deliberately keeps
# theoph_sample.csv's own existing convention of carrying Theoph's raw
# per-kg `Dose` column straight through as DOSE (not multiplied by Wt into an
# absolute mg dose) - theoph_sample.csv (a single-subject slice of the same
# source data) already does this, and this file should stay consistent with
# it rather than silently using a different dose convention for the same
# demo dataset family.
#
# Run from the package root:
#   Rscript data-raw/generate_theoph_full_demo.R

data("Theoph", package = "datasets")

theoph <- as.data.frame(Theoph)
out <- data.frame(
  USUBJID = as.character(theoph$Subject),
  ACTUAL_TIME = theoph$Time,
  CONC = theoph$conc,
  DOSE = theoph$Dose,
  ROUTE = "extravascular",
  stringsAsFactors = FALSE
)

out_path <- file.path("inst", "extdata", "theoph_full.csv")
write.csv(out, file = out_path, row.names = FALSE, quote = FALSE)
