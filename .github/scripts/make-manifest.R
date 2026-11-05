#!/usr/bin/env Rscript
# Writes SHA256SUMS and manifest.json for a directory of release assets, then
# verifies the checksums it just wrote.
#
# Usage: Rscript .github/scripts/make-manifest.R <assets-dir> [<Cargo.lock>]
#
# Covers every file in the directory except SHA256SUMS and manifest.json:
#   opnca_<ver>.tar.gz, opnca_<ver>-vendored.tar.gz   source packages
#   opnca_<ver>_R<minor>_<os>-<arch>.{tgz,zip}         binary packages
#   *_BUILD-INFO.txt, THIRD-PARTY-CRATES.tsv           diagnostics
#
# Binaries are described by their BUILD-INFO.txt (key: value lines written by
# the release workflow: platform, arch, r_minor, rustc, cargo, target). The
# manifest repeats the SHA-256 of src/rust/Cargo.lock so every asset can be
# tied to one dependency set. No package dependencies: only base R and
# tools::sha256sum (R >= 4.5), so it runs on a bare runner.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 1L) stop("usage: make-manifest.R <assets-dir> [<Cargo.lock>]", call. = FALSE)
dir <- normalizePath(args[1], mustWork = TRUE)
lock <- if (length(args) >= 2L) args[2] else "src/rust/Cargo.lock"
if (!file.exists(lock)) stop("Cargo.lock not found: ", lock, call. = FALSE)

die <- function(...) stop(sprintf(...), call. = FALSE)

if (!exists("sha256sum", envir = asNamespace("tools"))) {
  die("tools::sha256sum needs R >= 4.5 (this is R %s)", getRversion())
}
sha <- function(paths) unname(tools::sha256sum(paths))

lock_sha <- sha(lock)

assets <- sort(setdiff(list.files(dir), c("SHA256SUMS", "manifest.json")))
if (!length(assets)) die("no assets found in %s", dir)

# ---- classify ------------------------------------------------------------
read_info <- function(path) {
  lines <- readLines(path, warn = FALSE)
  lines <- lines[grepl("^[a-z0-9_]+: ", lines)]
  stats::setNames(sub("^[a-z0-9_]+: ", "", lines), sub(": .*$", "", lines))
}

kind_of <- function(f) {
  if (grepl("-vendored\\.tar\\.gz$", f)) return("source-vendored")
  if (grepl("\\.tar\\.gz$", f)) return("source")
  if (grepl("\\.(tgz|zip)$", f)) return("binary")
  if (grepl("_BUILD-INFO\\.txt$", f)) return("build-info")
  "other"
}

info_files <- file.path(dir, grep("_BUILD-INFO\\.txt$", assets, value = TRUE))
entries <- list()
for (f in assets) {
  path <- file.path(dir, f)
  kind <- kind_of(f)
  e <- list(
    asset = f, kind = kind, bytes = file.size(path), sha256 = sha(path),
    cargo_lock_sha256 = lock_sha
  )
  if (kind == "binary") {
    # Match by the `asset:` line, not by file name: a Windows binary has to be
    # called opnca_<version>.zip for install.packages(), so its name cannot
    # carry the platform and R minor that its BUILD-INFO.txt records.
    info_file <- info_files[vapply(info_files, function(i) identical(unname(read_info(i)[["asset"]]), f), NA)]
    if (length(info_file) != 1L) die("%s has no single matching BUILD-INFO.txt (found %d)", f, length(info_file))
    info <- read_info(info_file)
    need <- c("platform", "arch", "r_minor", "rustc", "cargo", "target")
    miss <- setdiff(need, names(info))
    if (length(miss)) die("%s is missing %s", basename(info_file), paste(miss, collapse = ", "))
    if (!identical(unname(info[["asset"]]), f)) {
      die("%s describes '%s', not '%s'", basename(info_file), info[["asset"]], f)
    }
    for (k in need) e[[k]] <- unname(info[[k]])
    # every binary must come from the dependency set the release was cut with
    if (!identical(unname(info[["cargo_lock_sha256"]]), lock_sha)) {
      die("%s was built from a different Cargo.lock than this checkout", f)
    }
  } else if (kind %in% c("source", "source-vendored")) {
    e$platform <- "source"
    e$arch <- "any"
    e$r_minor <- "any"
  }
  entries[[length(entries) + 1L]] <- e
}

kinds <- vapply(entries, `[[`, "", "kind")
if (!"source" %in% kinds) die("the normal source tarball is not in %s", dir)
if (!"source-vendored" %in% kinds) die("the -vendored source tarball is not in %s", dir)
if (!"binary" %in% kinds) die("no binary packages in %s", dir)

# ---- write SHA256SUMS (sha256sum -c format) ------------------------------
sums <- sprintf("%s  %s", vapply(entries, `[[`, "", "sha256"), vapply(entries, `[[`, "", "asset"))
writeLines(sums, file.path(dir, "SHA256SUMS"))

# ---- write manifest.json (hand-rolled; values are plain strings/numbers) --
esc <- function(x) {
  x <- gsub("\\\\", "\\\\\\\\", x)
  x <- gsub("\"", "\\\\\"", x)
  x <- gsub("\n", "\\\\n", x)
  x <- gsub("\r", "\\\\r", x)
  x <- gsub("\t", "\\\\t", x)
  sprintf("\"%s\"", x)
}
json_value <- function(v) if (is.numeric(v)) format(v, scientific = FALSE) else esc(as.character(v))
entry_json <- function(e) {
  keys <- c("asset", "kind", "platform", "arch", "r_minor", "rustc", "cargo", "target",
            "bytes", "sha256", "cargo_lock_sha256")
  keys <- keys[keys %in% names(e)]
  paste0("    {", paste(sprintf("%s: %s", esc(keys), vapply(e[keys], json_value, "")), collapse = ", "), "}")
}
pkg <- sub("^Package: *", "", grep("^Package:", readLines("DESCRIPTION"), value = TRUE)[1])
ver <- sub("^Version: *", "", grep("^Version:", readLines("DESCRIPTION"), value = TRUE)[1])
json <- c(
  "{",
  sprintf("  \"package\": %s,", esc(pkg)),
  sprintf("  \"version\": %s,", esc(ver)),
  sprintf("  \"cargo_lock_sha256\": %s,", esc(lock_sha)),
  "  \"assets\": [",
  paste(vapply(entries, entry_json, ""), collapse = ",\n"),
  "  ]",
  "}"
)
writeLines(json, file.path(dir, "manifest.json"))

# ---- verify what was written ---------------------------------------------
check <- strsplit(readLines(file.path(dir, "SHA256SUMS")), "  ", fixed = TRUE)
bad <- character()
for (pair in check) {
  if (!identical(sha(file.path(dir, pair[2])), pair[1])) bad <- c(bad, pair[2])
}
if (length(bad)) die("checksum mismatch after writing: %s", paste(bad, collapse = ", "))
if (Sys.which("sha256sum") != "") {
  old_wd <- setwd(dir)
  status <- system2("sha256sum", c("-c", "SHA256SUMS"), stdout = FALSE, stderr = FALSE)
  setwd(old_wd)
  if (!identical(status, 0L)) die("`sha256sum -c SHA256SUMS` failed in %s", dir)
}

cat(sprintf("Wrote SHA256SUMS and manifest.json for %d assets in %s\n", length(entries), dir))
cat(sums, sep = "\n")
