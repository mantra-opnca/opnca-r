#!/usr/bin/env bash
# Reports and checks what a Linux shared object (the opnca.so inside a binary
# package) needs from the machine it is installed on. (opnca-r#61)
#
#   .github/scripts/linux-so-check.sh glibc-min lib/opnca/libs/opnca.so     # 2.34
#   .github/scripts/linux-so-check.sh needed lib/opnca/libs/opnca.so        # one name per line
#   .github/scripts/linux-so-check.sh check-needed lib/opnca/libs/opnca.so  # fails on anything else
#   .github/scripts/linux-so-check.sh --le <a> <b>                          # exit 0 if a <= b
#
# glibc-min is the highest GLIBC_x.y symbol version the file references: the
# oldest glibc the binary loads on, recorded in BUILD-INFO.txt and manifest.json
# as glibc_min the way macos_min is for macOS. It prints nothing and exits
# non-zero when the file references no versioned glibc symbol at all (a musl
# build, or not an ELF object), so a workflow step cannot carry on with an empty
# value.
#
# check-needed fails when the file lists a shared library outside glibc and its
# companions, libstdc++, libgcc_s and R itself, because a stripped machine would
# not have it.
#
# The parsing is in --parse-glibc and --parse-needed, which read the text that
# `objdump -T` and `readelf -d` print on standard input, so it can be tested
# without an ELF file.
set -euo pipefail

# Compare dotted versions numerically: 2.17 <= 2.39, 2.2.5 <= 2.17, 2.39 <= 2.39.
version_le() {
  [ "$(printf '%s\n%s\n' "$1" "$2" | sort -t. -k1,1n -k2,2n -k3,3n | head -n1)" = "$1" ]
}

# Highest GLIBC_x.y in the text on stdin. GLIBC_PRIVATE and other non-numeric
# tags are ignored.
parse_glibc() {
  grep -Eo 'GLIBC_[0-9]+([.][0-9]+)*' | sed 's/^GLIBC_//' | sort -t. -k1,1n -k2,2n -k3,3n | tail -n1
}

# DT_NEEDED names from `readelf -d` text on stdin.
parse_needed() {
  awk '/\(NEEDED\)/ { if (match($0, /\[[^]]+\]/)) print substr($0, RSTART + 1, RLENGTH - 2) }'
}

# glibc itself and its companions, the C++ and GCC runtimes the Rust toolchain
# may link, and R's own library. Anything else is a library a stripped machine
# may lack.
ALLOWED='^(libc\.so\.6|libm\.so\.6|libdl\.so\.2|libpthread\.so\.0|librt\.so\.1|libutil\.so\.1|libgcc_s\.so\.1|libstdc\+\+\.so\.6|libR\.so|ld-linux-[a-z0-9_-]+\.so\.[0-9]+|ld\.so\.1)$'

case "${1:-}" in
  --le)
    [ "$#" -eq 3 ] || { echo "usage: linux-so-check.sh --le <a> <b>" >&2; exit 2; }
    version_le "$2" "$3"
    exit $?
    ;;
  --parse-glibc)
    out="$(parse_glibc)"
    [ -n "$out" ] || exit 1
    echo "$out"
    exit 0
    ;;
  --parse-needed)
    parse_needed
    exit 0
    ;;
  glibc-min | needed | check-needed)
    [ "$#" -eq 2 ] || { echo "usage: linux-so-check.sh $1 <shared object>" >&2; exit 2; }
    file="$2"
    [ -f "$file" ] || { echo "linux-so-check.sh: no such file: $file" >&2; exit 2; }
    ;;
  *)
    echo "usage: linux-so-check.sh glibc-min|needed|check-needed <shared object> | --le <a> <b>" >&2
    exit 2
    ;;
esac

case "$1" in
  glibc-min)
    command -v objdump >/dev/null || { echo "linux-so-check.sh: objdump not found" >&2; exit 2; }
    out="$(objdump -T "$file" | parse_glibc)"
    [ -n "$out" ] || { echo "linux-so-check.sh: no versioned glibc symbol in $file" >&2; exit 1; }
    echo "$out"
    ;;
  needed)
    command -v readelf >/dev/null || { echo "linux-so-check.sh: readelf not found" >&2; exit 2; }
    readelf -d "$file" | parse_needed
    ;;
  check-needed)
    command -v readelf >/dev/null || { echo "linux-so-check.sh: readelf not found" >&2; exit 2; }
    needed="$(readelf -d "$file" | parse_needed)"
    [ -n "$needed" ] || { echo "linux-so-check.sh: $file lists no shared libraries" >&2; exit 1; }
    printf '%s\n' "$needed"
    unexpected="$(printf '%s\n' "$needed" | grep -Ev "$ALLOWED" || true)"
    if [ -n "$unexpected" ]; then
      echo "linux-so-check.sh: $file needs libraries a stripped machine may lack:" >&2
      printf '%s\n' "$unexpected" | sed 's/^/  /' >&2
      exit 1
    fi
    ;;
esac
