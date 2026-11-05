#!/usr/bin/env bash
# Installs the -vendored source tarball with no network and an empty Cargo
# home, then proves that a missing vendored crate fails loudly instead of
# falling back to crates.io. Run by the release workflow (Linux) and usable
# locally (macOS uses sandbox-exec).
#
# Usage: .github/scripts/test-vendored-offline.sh <opnca_X.Y.Z-vendored.tar.gz>
#
# Cases, each with and without NOT_CRAN=true:
#   1. install succeeds, offline, from an empty CARGO_HOME
#   2. the build log shows `--locked --offline` for both Cargo commands
#   3. a deliberately removed crate makes the install fail with a Cargo error and
#      no "Updating crates.io index" / "Downloading" line
#
# Network is cut with `unshare -n` (Linux, needs sudo) or `sandbox-exec`
# (macOS). With neither available the run stops unless ALLOW_NETWORK=1.

set -euo pipefail

TARBALL="$(cd "$(dirname "${1:?usage: $0 <vendored tarball>}")" && pwd)/$(basename "$1")"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/opnca-offline.XXXXXX")"
trap 'rm -rf "${WORK}"' EXIT
LOGS="${LOGS_DIR:-${WORK}/logs}"
mkdir -p "${LOGS}"

die() { echo "FAIL: $*" >&2; exit 1; }

# ---- network cutter ----------------------------------------------------------
# sudo resets the environment (and replaces PATH with its secure_path), so
# anything the install needs must be handed across explicitly: the R library
# holding the package's R dependencies (R_LIBS_USER), the Rust toolchain
# (PATH, RUSTUP_HOME) and the like. An allowlist is used instead of `sudo -E`
# because -E depends on the sudoers policy of the runner. NOT_CRAN is
# deliberately absent: install_once sets or clears it per case.
PASSTHROUGH_VARS=(PATH HOME USER LOGNAME LANG LC_ALL TZ TMPDIR R_LIBS R_LIBS_USER R_LIBS_SITE \
                  R_HOME RUSTUP_HOME CARGO_NET_OFFLINE)
passthrough_env() {   # prints NAME=value for each variable that is set
  local v
  for v in "${PASSTHROUGH_VARS[@]}"; do
    [ -n "${!v:-}" ] && printf '%s\n' "${v}=${!v}"
  done
  return 0
}

cut_network() {   # cut_network <cmd...>
  local envargs=()
  while IFS= read -r line; do envargs+=("${line}"); done < <(passthrough_env)
  case "$(uname -s)" in
    Linux)
      if command -v unshare >/dev/null && sudo -n true 2>/dev/null; then
        # a new network namespace as root, then back to the calling user
        sudo -n unshare -n -- sudo -n -u "$(id -un)" env "${envargs[@]}" "$@"
        return
      fi ;;
    Darwin)
      if command -v sandbox-exec >/dev/null; then
        sandbox-exec -p '(version 1)(allow default)(deny network*)' "$@"
        return
      fi ;;
  esac
  [ "${ALLOW_NETWORK:-0}" = "1" ] || die "no way to cut the network here (set ALLOW_NETWORK=1 to run anyway)"
  echo "warning: running WITHOUT a network cut" >&2
  "$@"
}

# The network cut is real only if a plain request fails inside it.
if curl -fsS --max-time 5 https://index.crates.io/config.json >/dev/null 2>&1; then
  if cut_network curl -fsS --max-time 5 https://index.crates.io/config.json >/dev/null 2>&1; then
    [ "${ALLOW_NETWORK:-0}" = "1" ] || die "network is still reachable inside the cut"
  fi
fi

install_once() {   # install_once <tarball> <label> [NOT_CRAN value]
  local tarball="$1" label="$2" not_cran="${3:-}" lib="${WORK}/lib-${2}"
  mkdir -p "${lib}"
  # an empty cargo home, so nothing can be served from a local registry cache
  local chome="${WORK}/cargo-home-${label}"; rm -rf "${chome}"; mkdir -p "${chome}"
  # Everything is passed as arguments of `env`, so it survives sudo/unshare.
  local envargs=(-u NOT_CRAN "CARGO_HOME=${chome}")
  [ -n "${not_cran}" ] && envargs+=("NOT_CRAN=${not_cran}")
  set +e
  cut_network env "${envargs[@]}" R CMD INSTALL --library="${lib}" "${tarball}" \
    > "${LOGS}/install-${label}.log" 2>&1
  local rc=$?
  set -e
  return ${rc}
}

# ---- cases 1 and 2: the real tarball -----------------------------------------
for variant in default notcran; do
  nc=""; [ "${variant}" = "notcran" ] && nc="true"
  echo "== install ${variant} =="
  install_once "${TARBALL}" "${variant}" "${nc}" || { tail -40 "${LOGS}/install-${variant}.log" >&2; die "vendored install failed (${variant})"; }
  grep -q 'cargo build .*--locked --offline' "${LOGS}/install-${variant}.log" \
    || die "cargo build did not run with --locked --offline (${variant})"
  grep -q 'cargo run .*--locked --offline' "${LOGS}/install-${variant}.log" \
    || die "cargo run (document) did not run with --locked --offline (${variant})"
  if grep -Eq 'Updating crates.io index|Downloading crates|Downloaded ' "${LOGS}/install-${variant}.log"; then
    die "network activity in the vendored install log (${variant})"
  fi
done

# ---- case 3: a missing crate must fail, not fetch ----------------------------
echo "== missing crate =="
BROKEN_DIR="${WORK}/broken"; mkdir -p "${BROKEN_DIR}"
tar -xzf "${TARBALL}" -C "${BROKEN_DIR}"
(
  cd "${BROKEN_DIR}/opnca/src/rust"
  tar -xJf vendor.tar.xz
  victim="$(find vendor -maxdepth 1 -name 'itoa*' | head -n1)"; victim="${victim#vendor/}"
  [ -n "${victim}" ] || { echo "no itoa crate to remove" >&2; exit 1; }
  echo "removing vendor/${victim}"
  rm -rf "vendor/${victim}"
  tar -cJf vendor.tar.xz vendor
  rm -rf vendor
)
(cd "${BROKEN_DIR}" && tar -czf opnca_broken.tar.gz opnca)
if install_once "${BROKEN_DIR}/opnca_broken.tar.gz" broken "true"; then
  die "install succeeded with a vendored crate removed"
fi
grep -Eq 'no matching package|failed to (select|load|get)|offline' "${LOGS}/install-broken.log" \
  || { tail -40 "${LOGS}/install-broken.log" >&2; die "missing-crate failure did not look like a Cargo resolution error"; }
if grep -Eq 'Updating crates.io index|Downloading crates|Downloaded ' "${LOGS}/install-broken.log"; then
  die "the missing-crate install tried to use the network"
fi

echo "OK: offline vendored install passes (default and NOT_CRAN=true); a missing crate fails without touching the network."
echo "Logs: ${LOGS}"
