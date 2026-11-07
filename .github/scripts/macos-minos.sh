#!/usr/bin/env bash
# Prints the minimum macOS version a Mach-O file (a dylib, a .so) declares, e.g. 13.0.
#
#   .github/scripts/macos-minos.sh "$(R RHOME)/lib/libR.dylib"     # 13.0
#   .github/scripts/macos-minos.sh lib/opnca/libs/opnca.so         # 13.0
#
#   .github/scripts/macos-minos.sh --le <a> <b>    exit 0 if version a <= version b
#
# Newer toolchains write the version in LC_BUILD_VERSION (`minos`), older ones in
# LC_VERSION_MIN_MACOSX (`version`). A universal file lists one set per
# architecture: the highest is printed, as that is the one that limits where the
# file loads. Exits non-zero, printing nothing, when no version is found, so a
# workflow step cannot carry on with an empty value. (opnca-r#45)
set -euo pipefail

# Compare dotted versions numerically: 13.0 <= 15.0, 9.0 <= 10.15, 13.0 <= 13.0.0
version_le() {
  [ "$(printf '%s\n%s\n' "$1" "$2" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$1" ]
}

if [ "${1:-}" = "--le" ]; then
  [ "$#" -eq 3 ] || { echo "usage: macos-minos.sh --le <a> <b>" >&2; exit 2; }
  version_le "$2" "$3"
  exit $?
fi

[ "$#" -eq 1 ] || { echo "usage: macos-minos.sh <mach-o file> | --le <a> <b>" >&2; exit 2; }
file="$1"
[ -f "$file" ] || { echo "macos-minos.sh: no such file: $file" >&2; exit 2; }
command -v otool >/dev/null || { echo "macos-minos.sh: otool not found (macOS only)" >&2; exit 2; }

versions="$(otool -l "$file" | awk '
  $1 == "cmd" { cmd = $2 }
  cmd == "LC_BUILD_VERSION" && $1 == "minos" { print $2 }
  cmd == "LC_VERSION_MIN_MACOSX" && $1 == "version" { print $2 }
')"
[ -n "$versions" ] || { echo "macos-minos.sh: no minimum macOS version in $file" >&2; exit 1; }

printf '%s\n' "$versions" | sort -t. -k1,1n -k2,2n -k3,3n | tail -n1
