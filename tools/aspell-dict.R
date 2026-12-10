# Write .aspell/opnca.rds, the package word list that R's aspell checks read,
# from inst/WORDLIST. CRAN's DESCRIPTION spell check uses .aspell/defaults.R
# and this dictionary; it does not read inst/WORDLIST, which only the
# {spelling} package uses. Run from the package root after editing WORDLIST:
#
#   Rscript tools/aspell-dict.R
words <- readLines("inst/WORDLIST", encoding = "UTF-8")
words <- sort(unique(trimws(words[nzchar(trimws(words))])))
# aspell takes only letter words in its personal dictionary and rejects the
# whole check on anything else (such as "λz"), so keep ASCII letters with
# inner apostrophes and leave the rest to {spelling}.
words <- words[grepl("^[A-Za-z]([A-Za-z']*[A-Za-z])?$", words)]
dir.create(".aspell", showWarnings = FALSE)
saveRDS(words, ".aspell/opnca.rds", version = 2)
message("Wrote ", length(words), " words to .aspell/opnca.rds")
