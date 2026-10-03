#!/usr/bin/env bash
# Verifies (or with --fix, repairs) that every vendored Rust crate carries the
# upstream opnca version recorded in src/rust/UPSTREAM. This is the version of
# the Rust tool the crates were synced from -- NOT the R package version in
# DESCRIPTION/VERSION. Run from anywhere; needs only bash + awk.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
rust="$root/src/rust"
fix=false
[ "${1:-}" = "--fix" ] && fix=true

want="$(sed -n 's/^version=//p' "$rust/UPSTREAM" | head -n1 | tr -d '[:space:]')"
if ! [[ "$want" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "src/rust/UPSTREAM has no valid 'version=X.Y.Z' line (got '$want')." >&2
  exit 1
fi

bad=0
report() { echo "MISMATCH: $1" >&2; bad=1; }

# --- Cargo.toml: [workspace.package] and root [package] versions -------------
# Prints "section<TAB>version" for each top-level version line in those tables.
toml_versions() {
  awk '/^\[/ { sec=$0 } (sec=="[workspace.package]" || sec=="[package]") && /^version[ \t]*=/ {
         v=$0; gsub(/^version[ \t]*=[ \t]*["'\'']|["'\''][ \t]*$/, "", v); print sec "\t" v }' "$rust/Cargo.toml"
}
while IFS=$'\t' read -r sec have; do
  [ "$have" = "$want" ] || report "src/rust/Cargo.toml $sec version is $have, UPSTREAM says $want"
done < <(toml_versions)
[ "$(toml_versions | wc -l)" -eq 2 ] || report "src/rust/Cargo.toml: expected a version in both [workspace.package] and [package]"

# --- member crates must inherit, never hardcode ------------------------------
for m in "$rust"/crates/*/Cargo.toml; do
  grep -qE '^version\.workspace[ \t]*=[ \t]*true' "$m" ||
    report "${m#$root/} does not use 'version.workspace = true'"
done

# --- Cargo.lock: every opnca* package -----------------------------------------
lock_versions() {
  awk '/^name = "opnca(-[a-z-]+)?"$/ { n=$3; gsub(/"/, "", n); getline; v=$3; gsub(/"/, "", v); print n "\t" v }' "$rust/Cargo.lock"
}
while IFS=$'\t' read -r n have; do
  [ "$have" = "$want" ] || report "src/rust/Cargo.lock $n is $have, UPSTREAM says $want"
done < <(lock_versions)

if [ "$bad" -ne 0 ]; then
  if $fix; then
    # workspace.package + root package versions
    awk -v want="$want" '/^\[/ { sec=$0 }
      (sec=="[workspace.package]" || sec=="[package]") && /^version[ \t]*=/ { sub(/=.*/, "= \"" want "\"") } { print }' \
      "$rust/Cargo.toml" > "$rust/Cargo.toml.tmp" && mv "$rust/Cargo.toml.tmp" "$rust/Cargo.toml"
    # lock entries
    awk -v want="$want" '/^name = "opnca(-[a-z-]+)?"$/ { print; getline; sub(/=.*/, "= \"" want "\"") } { print }' \
      "$rust/Cargo.lock" > "$rust/Cargo.lock.tmp" && mv "$rust/Cargo.lock.tmp" "$rust/Cargo.lock"
    echo "Rewrote Cargo.toml / Cargo.lock to $want. Re-run without --fix to confirm." >&2
    exit 0
  fi
  echo "Fix with: .github/scripts/check-crate-versions.sh --fix" >&2
  exit 1
fi
echo "Rust crate versions OK ($want, matching src/rust/UPSTREAM)."
