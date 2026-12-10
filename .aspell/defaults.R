# Package defaults for R's aspell checks, read by CRAN's DESCRIPTION spell
# check. en_stats is listed because these dictionaries replace R's default
# rather than add to it. opnca.rds is written from inst/WORDLIST by
# tools/aspell-dict.R.
description <- list(
  encoding = "UTF-8",
  language = "en",
  dictionaries = c("en_stats", "opnca")
)
