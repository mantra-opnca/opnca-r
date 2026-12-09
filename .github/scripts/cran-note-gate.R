# Run R CMD check on a built source package the way CRAN does, then fail on any
# ERROR, any WARNING, or any NOTE line not listed in .github/cran-expected-notes.txt
# (opnca-r#12). Used by cran-check.yaml and by release.yaml's check-vendored job,
# so the two cannot drift apart.
#
# Usage: Rscript .github/scripts/cran-note-gate.R <tarball> [check_dir]
#
# Environment:
#   CRAN_GATE_MANUAL   "false" adds --no-manual (default: build the PDF manual,
#                      as CRAN does)
#   CRAN_GATE_LEVEL    "strict" (default) gates on ERROR, WARNING and unexpected
#                      NOTEs; "error" gates on ERROR only and reports the rest
#   CRAN_GATE_ALLOW    allowlist file (default .github/cran-expected-notes.txt)
#
# The _R_CHECK_* variables CRAN uses are set by the caller (see cran-check.yaml)
# so a local run can reproduce a CI leg exactly.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("usage: cran-note-gate.R <tarball> [check_dir]")
tarball <- normalizePath(args[[1]], mustWork = TRUE)
check_dir <- if (length(args) >= 2L) args[[2]] else "check"
manual <- !identical(tolower(Sys.getenv("CRAN_GATE_MANUAL", "true")), "false")
level <- Sys.getenv("CRAN_GATE_LEVEL", "strict")
allow_file <- Sys.getenv("CRAN_GATE_ALLOW", ".github/cran-expected-notes.txt")

if (!level %in% c("strict", "error")) stop("CRAN_GATE_LEVEL must be 'strict' or 'error'")

# ------------------------------------------------------------------ allowlist
read_rules <- function(path) {
  lines <- trimws(readLines(path, warn = FALSE, encoding = "UTF-8"))
  lines <- lines[nzchar(lines) & !startsWith(lines, "#")]
  parts <- strsplit(lines, " | ", fixed = TRUE)
  bad <- lengths(parts) != 2L
  if (any(bad)) stop("malformed rule(s) in ", path, ":\n", paste(lines[bad], collapse = "\n"))
  data.frame(
    title = trimws(vapply(parts, `[[`, "", 1L)),
    line = trimws(vapply(parts, `[[`, "", 2L)),
    stringsAsFactors = FALSE
  )
}
rules <- read_rules(allow_file)

# A NOTE block from rcmdcheck reads "checking <title> ... NOTE\n<body>".
# Returns the body lines no rule accounts for (all of them if no title matches).
unexplained_lines <- function(note) {
  lines <- strsplit(note, "\n", fixed = TRUE)[[1]]
  header <- lines[[1]]
  title <- sub("^checking (.*?) \\.\\.\\..*$", "\\1", header, perl = TRUE)
  body <- trimws(lines[-1])
  body <- body[nzchar(body)]
  hits <- rules[vapply(rules$title, function(re) grepl(re, title, perl = TRUE), logical(1)), ]
  if (nrow(hits) == 0L) return(c(header, body))
  ok <- vapply(body, function(l) any(vapply(hits$line, function(re) grepl(re, l, perl = TRUE), logical(1))), logical(1))
  if (length(body) == 0L) return(character())
  body[!ok]
}

# ---------------------------------------------------------------------- check
# Check the tarball under the name CRAN requires, PACKAGE_VERSION.tar.gz. The
# vendored build is called opnca_<version>-vendored.tar.gz, which older R CMD
# check (R 4.2) cannot map to its package directory; the renamed copy is also
# exactly the file to upload.
unpack <- tempfile("cran-gate-desc-")
desc_member <- grep("^[^/]+/DESCRIPTION$", utils::untar(tarball, list = TRUE), value = TRUE)[1]
utils::untar(tarball, files = desc_member, exdir = unpack)
desc <- read.dcf(file.path(unpack, desc_member))
canonical <- file.path(tempfile("cran-gate-"), sprintf("%s_%s.tar.gz", desc[1, "Package"], desc[1, "Version"]))
dir.create(dirname(canonical))
stopifnot(file.copy(tarball, canonical))
message("Checking ", basename(tarball), " as ", basename(canonical))
tarball <- canonical

# CRAN does not set NOT_CRAN. r-lib/actions/setup-r exports NOT_CRAN=true to
# every later step, which would turn off skip_on_cran() in the tests and the
# `-j 2` CRAN build flags in tools/config.R, so clear it here, whatever the
# caller set.
if (nzchar(Sys.getenv("NOT_CRAN"))) message("Clearing NOT_CRAN=", Sys.getenv("NOT_CRAN"), " (CRAN does not set it)")
Sys.unsetenv("NOT_CRAN")

check_args <- c("--as-cran", "--run-donttest", "--timings", if (!manual) "--no-manual")
message("R CMD check ", paste(check_args, collapse = " "), " ", basename(tarball))
message("NOT_CRAN=", Sys.getenv("NOT_CRAN", "<unset>"), "  _R_CHECK_CRAN_INCOMING_REMOTE_=",
        Sys.getenv("_R_CHECK_CRAN_INCOMING_REMOTE_"))

elapsed <- system.time(
  res <- rcmdcheck::rcmdcheck(
    tarball,
    args = check_args,
    error_on = "never",
    check_dir = check_dir
  )
)[["elapsed"]]

# -------------------------------------------------------------------- verdict
unexpected <- list()
for (note in res$notes) {
  left <- unexplained_lines(note)
  if (length(left)) unexpected[[length(unexpected) + 1L]] <- note
}

summary_lines <- c(
  sprintf("### R CMD check of `%s` on %s", basename(tarball), R.version.string),
  "",
  sprintf("%d error(s), %d warning(s), %d note(s), %d unexpected note(s); check took %.0f s.",
          length(res$errors), length(res$warnings), length(res$notes),
          length(unexpected), elapsed)
)

# slowest examples, from --timings (CRAN asks for a few seconds each at most)
timings <- list.files(check_dir, pattern = "-Ex\\.timings$", recursive = TRUE, full.names = TRUE)
if (length(timings)) {
  # whitespace-separated: each row ends in a tab, so sep = "\t" would misalign it
  tt <- utils::read.table(timings[[1]], header = TRUE, stringsAsFactors = FALSE)
  tt <- utils::head(tt[order(-tt$elapsed), c("name", "user", "system", "elapsed")], 5L)
  summary_lines <- c(summary_lines, "", "Slowest examples (s):", "",
                     "| example | user | system | elapsed |", "|---|---|---|---|",
                     sprintf("| %s | %.2f | %.2f | %.2f |", tt$name, tt$user, tt$system, tt$elapsed))
}

block <- function(label, items) {
  if (!length(items)) return(character())
  c("", paste0("#### ", label), "", unlist(lapply(items, function(x) c("```", x, "```"))))
}
summary_lines <- c(summary_lines,
                   block("Errors", res$errors),
                   block("Warnings", res$warnings),
                   block("Unexpected notes", unexpected),
                   block("Expected notes", setdiff(res$notes, unexpected)))

writeLines(summary_lines)
step_summary <- Sys.getenv("GITHUB_STEP_SUMMARY")
if (nzchar(step_summary)) cat(summary_lines, file = step_summary, sep = "\n", append = TRUE)

failed <- length(res$errors) > 0L ||
  (level == "strict" && (length(res$warnings) > 0L || length(unexpected) > 0L))
if (failed) {
  message("\nFAIL: see above. A NOTE that is expected and explained to CRAN goes in ",
          allow_file, " and cran-comments.md.")
  quit(status = 1L)
}
message("\nPASS")
