#!/usr/bin/env bash
# ==============================================================================
# opnca: build the two release source packages without touching the working tree
# ==============================================================================
#   opnca_<ver>.tar.gz            normal source package (Cargo fetches crates)
#   opnca_<ver>-vendored.tar.gz   same package plus src/rust/vendor.tar.xz, the
#                                 Cargo sources it needs, for offline installs
#   THIRD-PARTY-CRATES.tsv        name, version, license and source of every
#                                 crate in Cargo.lock (audit aid for the vendored
#                                 archive)
#
# Each package is built from its own clean copy of the tracked files, so a
# vendored archive, an unpacked vendor/ tree or compiled objects cannot leak
# into the other package or into a later build. The tracked files are taken as
# they are in the working tree, so run this after the release metadata sync.
#
# Usage: tools/build_release_packages.sh [OUT_DIR]      (default: ./dist)
#   BUILD_ARGS   arguments for `R CMD build`
#                (default: --compact-vignettes=gs+qpdf, as the release workflow)
#
# See vignettes/articles/install.Rmd ("For maintainers") for how to audit the
# result.
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
OUT_DIR="${1:-${PKG_ROOT}/dist}"
BUILD_ARGS="${BUILD_ARGS---compact-vignettes=gs+qpdf}"

cd "${PKG_ROOT}"

PKG="$(sed -n 's/^Package: *//p' DESCRIPTION | head -n1 | tr -d '[:space:]')"
VERSION="$(sed -n 's/^Version: *//p' DESCRIPTION | head -n1 | tr -d '[:space:]')"
NORMAL="${PKG}_${VERSION}.tar.gz"
VENDORED="${PKG}_${VERSION}-vendored.tar.gz"

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"
rm -f "${OUT_DIR}/${NORMAL}" "${OUT_DIR}/${VENDORED}" "${OUT_DIR}/THIRD-PARTY-CRATES.tsv"

WORK="$(mktemp -d "${TMPDIR:-/tmp}/opnca-release.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT

die() { echo "ERROR: $*" >&2; exit 1; }

# Copy the tracked files, as they are in the working tree, into $1.
stage_tree() {
  local dest="$1"
  mkdir -p "${dest}"
  git ls-files -z --cached | while IFS= read -r -d '' f; do
    [ -e "$f" ] && printf '%s\0' "$f"
  done | tar --null -T - -cf - | tar -xf - -C "${dest}"
}

# GNU tar can write a reproducible archive; bsdtar (macOS) cannot sort.
tar_reproducible_flags() {
  if tar --version 2>/dev/null | grep -q 'GNU tar'; then
    echo "--sort=name --mtime=@0 --owner=0 --group=0 --numeric-owner"
  fi
}

# ------------------------------------------------------------------ 1. normal
echo "[1/4] Building ${NORMAL} ..."
NORMAL_STAGE="${WORK}/normal/${PKG}"
stage_tree "${NORMAL_STAGE}"
# shellcheck disable=SC2086
(cd "${WORK}/normal" && R CMD build ${BUILD_ARGS} "${PKG}" > "${WORK}/build-normal.log" 2>&1) \
  || { cat "${WORK}/build-normal.log" >&2; die "R CMD build failed for the normal package"; }
mv "${WORK}/normal/${NORMAL}" "${OUT_DIR}/${NORMAL}"

# ----------------------------------------------------------------- 2. vendored
echo "[2/4] Vendoring Cargo sources (cargo vendor --locked) ..."
VENDOR_STAGE="${WORK}/vendored/${PKG}"
stage_tree "${VENDOR_STAGE}"
(
  cd "${VENDOR_STAGE}/src/rust"
  cargo vendor --locked vendor > "${WORK}/cargo-vendor.log" 2>&1 \
    || { cat "${WORK}/cargo-vendor.log" >&2; die "cargo vendor --locked failed (does Cargo.lock need updating?)"; }
  # --locked already refuses to change the lockfile; check it explicitly too
  cmp -s Cargo.lock "${PKG_ROOT}/src/rust/Cargo.lock" || die "Cargo.lock changed while vendoring"
  # Third-party inventory (name, version, license, source) for the audit,
  # read through the same source replacement the build uses.
  cargo metadata --locked --offline --format-version 1 \
      --config 'source.crates-io.replace-with="vendored-sources"' \
      --config 'source.vendored-sources.directory="vendor"' \
    | jq -r '.packages[] | select(.source != null) | [.name, .version, (.license // "UNSPECIFIED"), .source] | @tsv' \
    | sort > "${OUT_DIR}/THIRD-PARTY-CRATES.tsv" \
    || echo "warning: could not write THIRD-PARTY-CRATES.tsv" >&2
  # inst/AUTHORS (the vendored crates' authors and licenses, which DESCRIPTION
  # refers to) must describe exactly the crates being shipped (opnca-r#12).
  (cd "${VENDOR_STAGE}" && Rscript tools/vendor-authors.R "${WORK}/AUTHORS" "${VENDOR_STAGE}/src/rust/vendor") \
    > "${WORK}/vendor-authors.log" 2>&1 \
    || { cat "${WORK}/vendor-authors.log" >&2; die "tools/vendor-authors.R failed"; }
  if ! cmp -s "${WORK}/AUTHORS" "${PKG_ROOT}/inst/AUTHORS"; then
    diff "${PKG_ROOT}/inst/AUTHORS" "${WORK}/AUTHORS" >&2 || true
    die "inst/AUTHORS is out of date with Cargo.lock: run Rscript tools/vendor-authors.R and commit it"
  fi
  # shellcheck disable=SC2046
  tar $(tar_reproducible_flags) -cf - vendor | xz -T1 > vendor.tar.xz
  rm -rf vendor
)

echo "[3/4] Building ${VENDORED} ..."
# shellcheck disable=SC2086
(cd "${WORK}/vendored" && R CMD build ${BUILD_ARGS} "${PKG}" > "${WORK}/build-vendored.log" 2>&1) \
  || { cat "${WORK}/build-vendored.log" >&2; die "R CMD build failed for the vendored package"; }
mv "${WORK}/vendored/${NORMAL}" "${OUT_DIR}/${VENDORED}"

# ------------------------------------------------------------------ 3. verify
echo "[4/4] Checking both archives ..."

# Anything that must never be in a release archive.
LEAKS='(^|/)(target|\.cargo)(/|$)|\.(o|so|dll|dylib|a)$|^[^/]+/src/(rust/)?vendor(/|$)'

check_archive() {
  local archive="$1" want_vendor="$2" listing
  listing="$(tar -tzf "${archive}")"

  local name version
  name="$(tar -xzOf "${archive}" "${PKG}/DESCRIPTION" | sed -n 's/^Package: *//p' | tr -d '[:space:]')"
  version="$(tar -xzOf "${archive}" "${PKG}/DESCRIPTION" | sed -n 's/^Version: *//p' | tr -d '[:space:]')"
  [ "${name}" = "${PKG}" ] || die "${archive}: DESCRIPTION Package is '${name}', expected '${PKG}'"
  [ "${version}" = "${VERSION}" ] || die "${archive}: DESCRIPTION Version is '${version}', expected '${VERSION}'"

  if echo "${listing}" | grep -Eq "${LEAKS}"; then
    echo "${listing}" | grep -E "${LEAKS}" | head -20 >&2
    die "${archive}: contains build leftovers (target, .cargo, objects or an unpacked vendor tree)"
  fi

  local has_vendor=false
  echo "${listing}" | grep -qx "${PKG}/src/rust/vendor.tar.xz" && has_vendor=true
  if [ "${want_vendor}" = "yes" ] && [ "${has_vendor}" != "true" ]; then
    die "${archive}: src/rust/vendor.tar.xz is missing"
  fi
  if [ "${want_vendor}" = "no" ] && [ "${has_vendor}" = "true" ]; then
    die "${archive}: must not contain src/rust/vendor.tar.xz"
  fi

  # the Rust crates that are shipped as path dependencies and the pin file
  for f in src/rust/UPSTREAM src/rust/Cargo.lock src/rust/crates/opnca-types/Cargo.toml inst/AUTHORS inst/COPYRIGHTS; do
    echo "${listing}" | grep -qx "${PKG}/${f}" || die "${archive}: ${f} is missing"
  done
}

check_archive "${OUT_DIR}/${NORMAL}" no
check_archive "${OUT_DIR}/${VENDORED}" yes

# Every registry crate in Cargo.lock must be in the nested archive.
NESTED="${WORK}/nested.list"
tar -xzOf "${OUT_DIR}/${VENDORED}" "${PKG}/src/rust/vendor.tar.xz" | tar -tJf - > "${NESTED}" \
  || die "the nested vendor.tar.xz cannot be read"
missing=0
while IFS=$'\t' read -r crate ver; do
  if ! grep -Eq "^vendor/(${crate}|${crate}-${ver})/Cargo.toml$" "${NESTED}"; then
    echo "missing from vendor.tar.xz: ${crate} ${ver}" >&2
    missing=1
  fi
done < <(awk '
  /^\[\[package\]\]/ { name=""; ver=""; src="" }
  /^name = /    { gsub(/"/, "", $3); name=$3 }
  /^version = / { gsub(/"/, "", $3); ver=$3 }
  /^source = /  { src=$3; if (src ~ /registry\+/) print name "\t" ver }
' "${PKG_ROOT}/src/rust/Cargo.lock")
[ "${missing}" = "0" ] || die "vendor.tar.xz does not cover every registry crate in Cargo.lock"

if [ -s "${OUT_DIR}/THIRD-PARTY-CRATES.tsv" ] && grep -q $'\tUNSPECIFIED\t' "${OUT_DIR}/THIRD-PARTY-CRATES.tsv"; then
  echo "warning: crates without a license field (check their LICENSE files):" >&2
  grep $'\tUNSPECIFIED\t' "${OUT_DIR}/THIRD-PARTY-CRATES.tsv" >&2
fi

echo "------------------------------------------------------------------------"
ls -l "${OUT_DIR}/${NORMAL}" "${OUT_DIR}/${VENDORED}"
[ -f "${OUT_DIR}/THIRD-PARTY-CRATES.tsv" ] && wc -l "${OUT_DIR}/THIRD-PARTY-CRATES.tsv"
echo "OK: both packages carry ${PKG} ${VERSION}; only the vendored one has src/rust/vendor.tar.xz."
