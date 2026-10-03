//! Guards against version drift in the vendored crates: the crate version must
//! equal the upstream opnca release recorded in `src/rust/UPSTREAM`.
//! (Replaces upstream's monorepo-only test, which read a root VERSION file.)

#[test]
fn crate_version_matches_upstream_record() {
    let upstream = include_str!("../../../UPSTREAM");
    let want = upstream
        .lines()
        .find_map(|l| l.strip_prefix("version="))
        .expect("src/rust/UPSTREAM must contain a `version=X.Y.Z` line")
        .trim();
    assert_eq!(
        env!("CARGO_PKG_VERSION"),
        want,
        "crate version drifted from src/rust/UPSTREAM; run .github/scripts/check-crate-versions.sh --fix"
    );
}
