# Vendored front-end assets

Bundled so `opnca_app()` works offline (no CDN requests). The package-level
copyright notice for these files, with their upstream sources, is
`inst/COPYRIGHTS` (installed as `COPYRIGHTS`).

| File | Upstream | License |
|------|----------|---------|
| `plotly-cartesian.min.js` | plotly.js cartesian bundle v2.35.2 (`plotly.js-cartesian-dist-min`) | MIT (notice in the file header; bundled libraries in `plotly-cartesian.min.js.LICENSE.txt`) |
| `fonts/inter-latin-wght-normal.woff2` | Inter variable, latin subset (`@fontsource-variable/inter` 5.1.0) | SIL OFL 1.1, see `fonts/OFL-Inter.txt` |

Bump versions deliberately (never `@latest`) for reproducibility, and update
`inst/COPYRIGHTS` with them.
