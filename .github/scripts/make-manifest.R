#!/usr/bin/env Rscript
# Writes SHA256SUMS and manifest.json for a directory of release assets, then
# verifies the checksums it just wrote.
#
# Usage: Rscript .github/scripts/make-manifest.R <assets-dir> [<Cargo.lock>]
#
# Covers every file in the directory except SHA256SUMS and manifest.json:
#   opnca_<ver>.tar.gz, opnca_<ver>-vendored.tar.gz   source packages
#   opnca_<ver>_R<minor>_<os>-<arch>.{tgz,zip,tar.gz}  binary packages (.tar.gz on Linux)
#   *_BUILD-INFO.txt, THIRD-PARTY-CRATES.tsv           diagnostics
#
# Binaries are described by their BUILD-INFO.txt (key: value lines written by
# the release workflow: platform, arch, r_minor, r_version, rustc, cargo,
# target). The manifest repeats the SHA-256 of src/rust/Cargo.lock so every
# asset can be tied to one dependency set, and names the commit the release
# was built from. Consumers choose assets from the manifest (kind, platform,
# arch, r_minor), never by file name. No package dependencies: only base R and
# tools::sha256sum (R >= 4.5), so it runs on a bare runner.
#
# manifest.json:
#   schema_version      1; raised only for a change that breaks a reader
#   package, version    from DESCRIPTION
#   source_commit       the git commit every binary was built from
#   cargo_lock_sha256   SHA-256 of src/rust/Cargo.lock
#   assets[]            asset, kind, platform, arch, r_minor, [r_version, rustc,
#                       cargo, target for binaries; macos_min for macOS ones,
#                       glibc_min for Linux ones],
#                       bytes, sha256, cargo_lock_sha256
#
# macos_min is the lowest macOS version the binary's shared object declares
# (`minos`, from otool), taken from the BUILD-INFO.txt the workflow wrote after
# checking it against R's own libR.dylib. It is required for every macOS binary
# and absent for the others, so a consumer can tell before installing whether a
# binary loads on their macOS (opnca-r#45).
#
# glibc_min is the Linux counterpart: the highest GLIBC_ symbol version the
# binary's shared object references, taken from the BUILD-INFO.txt the workflow
# wrote after checking it against the release's glibc baseline. It is required
# for every Linux binary and absent for the others (opnca-r#61). A Linux binary
# is a .tar.gz, like the source packages, so a binary is recognised by its
# release name (_R<minor>_<os>-<arch>), not by the extension.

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

# A binary is named opnca_<ver>_R<minor>_<os>-<arch>.<ext>. That is checked first
# because a Linux binary is a .tar.gz, the same extension as the source packages.
binary_name <- "^opnca_[0-9][0-9.]*_R[0-9]+[.][0-9]+_[a-z]+-[a-z0-9_]+\\.(tgz|zip|tar\\.gz)$"
kind_of <- function(f) {
  if (grepl(binary_name, f)) return("binary")
  if (grepl("-vendored\\.tar\\.gz$", f)) return("source-vendored")
  if (grepl("\\.tar\\.gz$", f)) return("source")
  if (grepl("\\.(tgz|zip)$", f)) return("binary")
  if (grepl("_BUILD-INFO\\.txt$", f)) return("build-info")
  "other"
}

info_files <- file.path(dir, grep("_BUILD-INFO\\.txt$", assets, value = TRUE))
entries <- list()
commits <- character()
for (f in assets) {
  path <- file.path(dir, f)
  kind <- kind_of(f)
  e <- list(
    asset = f, kind = kind, bytes = file.size(path), sha256 = sha(path),
    cargo_lock_sha256 = lock_sha
  )
  if (kind == "binary") {
    # Match by the `asset:` line, not by file name.
    info_file <- info_files[vapply(info_files, function(i) identical(unname(read_info(i)[["asset"]]), f), NA)]
    if (length(info_file) != 1L) die("%s has no single matching BUILD-INFO.txt (found %d)", f, length(info_file))
    info <- read_info(info_file)
    need <- c("platform", "arch", "r_minor", "r_version", "rustc", "cargo", "target")
    miss <- setdiff(need, names(info))
    if (length(miss)) die("%s is missing %s", basename(info_file), paste(miss, collapse = ", "))
    if (!identical(unname(info[["asset"]]), f)) {
      die("%s describes '%s', not '%s'", basename(info_file), info[["asset"]], f)
    }
    for (k in need) e[[k]] <- unname(info[[k]])
    if (identical(unname(info[["platform"]]), "macos")) {
      min_ok <- "macos_min" %in% names(info) && grepl("^[0-9]+([.][0-9]+){1,2}$", info[["macos_min"]])
      if (!min_ok) {
        die("%s is a macOS binary but %s has no valid macos_min (the minimum macOS version of its libs/opnca.so)",
            f, basename(info_file))
      }
      e$macos_min <- unname(info[["macos_min"]])
    }
    if (identical(unname(info[["platform"]]), "linux")) {
      min_ok <- "glibc_min" %in% names(info) && grepl("^[0-9]+([.][0-9]+){1,2}$", info[["glibc_min"]])
      if (!min_ok) {
        die("%s is a Linux binary but %s has no valid glibc_min (the highest glibc symbol version of its libs/opnca.so)",
            f, basename(info_file))
      }
      baseline <- if ("glibc_baseline" %in% names(info)) unname(info[["glibc_baseline"]]) else ""
      if (!grepl("^[0-9]+([.][0-9]+){1,2}$", baseline)) {
        die("%s does not record the release glibc baseline (glibc_baseline), so glibc_min cannot be checked",
            basename(info_file))
      }
      if (numeric_version(unname(info[["glibc_min"]])) > numeric_version(baseline)) {
        die("%s needs glibc %s, which is newer than the release baseline (%s)",
            f, info[["glibc_min"]], baseline)
      }
      e$glibc_min <- unname(info[["glibc_min"]])
    }
    commits <- c(commits, unname(info[["source_commit"]]))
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

# ---- the commit the release was built from -------------------------------
# Every binary records it; they must agree, and agree with this checkout.
commits <- unique(commits[nzchar(commits)])
if (length(commits) != 1L || !grepl("^[0-9a-f]{40}$", commits)) {
  die("the BUILD-INFO.txt files do not name one source_commit (found: %s)", paste(commits, collapse = ", "))
}
head <- tryCatch(suppressWarnings(system2("git", c("rev-parse", "HEAD"), stdout = TRUE, stderr = FALSE)),
                 error = function(e) character())
if (length(head) == 1L && grepl("^[0-9a-f]{40}$", head) && !identical(head, commits)) {
  die("the binaries were built from %s but this checkout is %s", commits, head)
}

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
  keys <- c("asset", "kind", "platform", "arch", "r_minor", "r_version", "rustc", "cargo", "target",
            "macos_min", "glibc_min", "bytes", "sha256", "cargo_lock_sha256")
  keys <- keys[keys %in% names(e)]
  paste0("    {", paste(sprintf("%s: %s", esc(keys), vapply(e[keys], json_value, "")), collapse = ", "), "}")
}
pkg <- sub("^Package: *", "", grep("^Package:", readLines("DESCRIPTION"), value = TRUE)[1])
ver <- sub("^Version: *", "", grep("^Version:", readLines("DESCRIPTION"), value = TRUE)[1])
json <- c(
  "{",
  "  \"schema_version\": 1,",
  sprintf("  \"package\": %s,", esc(pkg)),
  sprintf("  \"version\": %s,", esc(ver)),
  sprintf("  \"source_commit\": %s,", esc(commits)),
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
