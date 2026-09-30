# opnca app end-to-end tests

Playwright specs that drive a real `opnca_app()` (a fresh R process per spec
file). Node-only dev tooling; not part of the built R package.

```sh
cd tests/e2e
npm ci
npx playwright test                       # everything
npx playwright test specs/app.spec.js     # feature checks
npx playwright test specs/workflows.spec.js
npx playwright test specs/fuzz.spec.js
```

Requires the package to be installed (`R CMD INSTALL .`) with the suggested
packages (plumber2, reqres, ...). Useful environment variables:

| Variable | Effect |
|---|---|
| `OPNCA_APP_URL` | Test an already-running app instead of spawning one |
| `CHROMIUM_PATH` | Use a system Chromium instead of Playwright's bundled build |
| `RSCRIPT_PATH` | Rscript to launch the app with |

## What each spec is for

* `app.spec.js` - expected behaviour of each feature.
* `workflows.spec.js` - multi-step journeys (happy path, bad data, wrong column
  choices, extreme rules, deep links and history, phone size, large cohorts,
  exclusions by hand and by rule, terminal phase only when estimated, code
  panels) plus one test per awkward CSV in `helpers/fixtures.js`
  (`EDGE_FILES`). After every step the shared invariants in
  `helpers/invariants.js` are checked: no uncaught exceptions or server errors,
  every rejected request is explained to the user, one consistent visible view,
  no `undefined`/`NaN` text, nothing left busy, charts rendered, no horizontal
  scroll, every control named, terminal-phase UI shown only when it is an
  estimand.
* `fuzz.spec.js` - seeded pseudo-random but plausible sessions built from the
  actions in `helpers/fuzz.js` (uploads of awkward files, remapping columns,
  rule edits, exclusions, running analyses, resizing, reloading, history
  navigation ...), with the same invariants after every action.

### Reproducing a random-session failure

A failing session prints its seed and the list of actions, and writes them to
`test-results/.../fuzz-trace-seed-N.json` with a screenshot. Replay it with

```sh
FUZZ_SEED=1234 FUZZ_STEPS=40 npx playwright test specs/fuzz.spec.js
```

`FUZZ_SEEDS=1,2,3` runs several fixed seeds (default `11,22,33`), `FUZZ_STEPS`
sets the session length (default 30) and `FUZZ_RANDOM=N` adds N sessions with
fresh time-based seeds (printed so a red run can be replayed).

## Screenshots

`node screenshots.js` regenerates the images used by the pkgdown app article
(`vignettes/articles/img/`) from a real app.

## Note on iterating on `inst/www`

The spawned app serves the *installed* copy of `inst/www`. After editing
front-end files either reinstall the package or copy the files over the
installed `www/` directory (`system.file("www", package = "opnca")`).
