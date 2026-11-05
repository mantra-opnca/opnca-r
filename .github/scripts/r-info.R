#!/usr/bin/env Rscript
# Prints one fact about the running R, with no trailing newline, so a workflow
# step can use it in $(...) on every platform. This is a script rather than
# `Rscript -e '...'` because the quoting and backslash rules of -e differ
# between shells and operating systems (a "\\." in -e is mangled on macOS).
#
#   Rscript .github/scripts/r-info.R minor           # 4.6
#   Rscript .github/scripts/r-info.R version         # 4.6.1
#   Rscript .github/scripts/r-info.R sha256 <file>   # SHA-256 of a file
args <- commandArgs(trailingOnly = TRUE)
what <- if (length(args)) args[1] else ""
switch(what,
  minor = cat(R.version$major, sub("[.].*", "", R.version$minor), sep = "."),
  version = cat(as.character(getRversion())),
  sha256 = {
    if (length(args) < 2L) stop("sha256 needs a file", call. = FALSE)
    cat(unname(tools::sha256sum(args[2])))
  },
  stop("usage: r-info.R minor | version | sha256 <file>", call. = FALSE)
)
