#!/usr/bin/env bash
# ==============================================================================
# opnca: Build CRAN-compliant self-contained R source package (.tar.gz)
# ==============================================================================
# 1. Vendors crates.io dependencies via `cargo vendor` into src/rust/vendor.tar.xz
# 2. Cleans build artifacts and temp files
# 3. Executes `R CMD build .` to generate a self-contained source tarball
# ==============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

cd "${PKG_ROOT}"

echo "========================================================================"
echo " Packaging opnca R package for CRAN"
echo " Package root: ${PKG_ROOT}"
echo "========================================================================"

echo "[1/4] Cleaning previous build artifacts..."
rm -rf src/*.o src/*.so src/*.dll src/rust/target src/rust/vendor src/rust/vendor.tar.xz src/.cargo

echo "[2/4] Vendoring crates.io dependencies for offline CRAN build..."
cd src/rust
cargo vendor vendor > /dev/null

echo "[3/4] Compressing vendored dependencies into src/rust/vendor.tar.xz..."
tar -cJf vendor.tar.xz vendor
rm -rf vendor
cd "${PKG_ROOT}"

echo "[4/4] Building R package tarball..."
R CMD build .

echo "========================================================================"
echo " CRAN package build complete!"
echo " Output: $(ls -t ../opnca_*.tar.gz 2>/dev/null | head -n 1 || ls -t opnca_*.tar.gz 2>/dev/null | head -n 1)"
echo " Verify with: R CMD check --as-cran <tarball>"
echo "========================================================================"
