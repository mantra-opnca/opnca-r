# opnca (development version)

## Installing on Windows and the CRAN checks (#12)

* Installing the source package on Windows no longer hangs in `configure`. The configure script checked the vendored crate archive with `tar -tJf`, and on Windows R runs System32's `tar.exe`, which may pipe the archive through an external `xz` that hangs. Configure now reads only the archive's header and runs no `tar` or `xz`; the archive is still unpacked by `Makevars.win`. CRAN's incoming check found this.
* The app vignette links to the screenshot tour on the package website, not to a page that the installed package does not have.
* The package has the word list that R's aspell checks read (`.aspell/`, written from `inst/WORDLIST` by `tools/aspell-dict.R`), so CRAN's spell check of DESCRIPTION accepts its pharmacokinetic terms. The CRAN-parity check now runs that spell check, and the URL checks of the built documentation, on R-devel.

# opnca 0.3.5

## Preparation for CRAN (#12)

* A new CRAN-parity check (`cran-check.yaml`) builds the vendored source package, the one that goes to CRAN, and runs `R CMD check --as-cran --run-donttest` on it with the PDF manual built. It runs on r-devel (with the remote incoming checks on), on R release for Linux, macOS and Windows, and on R 4.2, the oldest R that DESCRIPTION allows. It also flags examples, tests and vignettes that use more than two cores. Any ERROR or WARNING, or a NOTE not listed in `.github/cran-expected-notes.txt`, fails it. The release workflow's check of the vendored tarball uses the same gate.
* Installing the vendored source package no longer runs the `document` binary, which rewrote `R/extendr-wrappers.R` in the package source during installation. The committed wrappers are used as they are, and only one Rust artifact is compiled. Installs from a development checkout still regenerate the wrappers.
* `cleanup` and `cleanup.win` remove what the Rust build leaves in `src/`, `configure.win` is executable, and `tools/build_cran_package.sh` is gone: `tools/build_release_packages.sh` is the one way to build the source packages.
* DESCRIPTION names the copyright holders of the bundled code: the authors of the vendored Rust crates, listed with versions, licenses and repositories in `inst/AUTHORS` (written by `tools/vendor-authors.R`, and checked against `Cargo.lock` on every release build), and Plotly, Inc. and the Inter Project Authors for the app's plotly.js bundle and font, described in `inst/COPYRIGHTS`. The plotly.js license notice that the bundle refers to is now shipped next to it.
* The title spells out noncompartmental analysis, the description says more about what the package computes, and `Language: en-GB` matches the documentation's spelling.
* Every exported function documents its return value, `OpncaAppSession` documents what each method returns, and `?opnca-package` gives an overview. The examples of `opnca_app()`, `opnca_serve()`, `stop_opnca_app()`, `as_numpy()` and `OpncaAppSession` run only in interactive sessions, since they start a server, block, or need Python.
* Tests that start a server or a child R process, or that use Python through reticulate, are skipped on CRAN. They still run in development and CI checks.
* App: cancelling an analysis job right after starting it now always stops its worker process. The cancel looked the worker up by an environment marker that exists only once the process has started R, so a cancel in the first moments found nothing, and the worker kept running in the background (21 of 40 immediate cancels in a local run). The worker is now also stopped by its process id. The CRAN-parity check found this as a failing test.
* The unused `ndarray` 0.15 dependency of the binding crate is removed, so the vendored archive is smaller.

# opnca 0.3.4

## Windows build with Rust 1.100 (no issue)

* The Windows build links `synchronization` as well. Rust 1.100's standard library uses `WakeByAddressSingle` on Windows, so building from source with it failed at link time with an undefined reference. Builds with an older Rust are unchanged.

## Guidance hook for an embedding launcher (#63)

* App: a launcher that frames the app on its own origin can point a tutorial at two controls and ask whether the run on screen is saved. The Export rail button carries `data-target="opnca.nav.export"` and *Save to run folder* carries `data-target="opnca.export.save"`. A new `embed.js` answers a `postMessage` of the form `{type: "guidance", v: 1, op, id, seq}`. `highlight` outlines the control and replies `shown`, or replies `absent` when the control isn't on screen. `clear` removes the outline. `condition` with `opnca.run.saved` replies `true` once the results on screen have been saved to the run folder, and `false` again once an analysis with other settings is on screen. An unknown id gets `unknown`.
* Only a message from the parent window on the app's own origin is read, and replies go only to that window. A highlight never moves focus, changes the view or clicks. When the app is not in a frame, `embed.js` does nothing.
* `GET /api/v1/health` lists the ids under `data$guidance` (`version`, `targets`, `conditions`). The "Running under a supervisor" section of the interactive-app article describes the messages.

# opnca 0.3.3

## Excluded, predose, BLQ and missing rows in FIM and the other row-level analyses (#60)

* `opnca_fim()` takes `excluded`, `blq` and `missing` (names of logical columns of `data`), and resolves each row's state before it builds any profile. Excluded rows are left out and may have a blank dose, route or concentration. Missing rows have no assay result and are dropped, never turned into a zero. BLQ rows stay in the fit as left-censored observations at the profile's LLOQ, under the lognormal error model, and a BLQ row with no LLOQ is an error because no limit (and no LLOQ/2) is assumed. A name that is not a column is an error, and so is `NA` in a mask, which names the row.
* A retained row at a negative time (a predose sample) cannot be fitted, because the model starts at the dose. `predose = "omit"` (the default) leaves it out of the fit and counts it. `predose = "error"` refuses it. It is never moved to time 0, treated as a postdose observation, or forced to zero. A predose row that is flagged in `excluded` is counted as excluded.
* `lloq` is applied per profile. Profiles measured with different limits can be fitted together, where only the first value of the column used to apply to the whole cohort. A profile whose own retained rows carry more than one LLOQ is refused, with the profile named.
* Dose, route and infusion duration are read from each profile's first retained row, never from an excluded row or another profile. A profile whose first retained row has no usable dose, or whose retained rows state two different doses, routes or infusion durations, stops the call and names the profile and the data rows. This replaces the rule that the last positive dose in the file won. An infusion with no `infusion_duration` is an error instead of a one-hour default.
* A profile whose rows are all excluded is skipped. It is not in any cohort count, estimate or denominator, and a profile that is skipped for another reason (for example fewer than three usable post-dose points) is skipped the same way. The result has `observation_accounting`, one row per profile in `data` with its supplied, retained, excluded, missing, predose and BLQ row counts, a status and a reason, and `skipped_profiles`, the skipped rows of it. If no profile can be fitted, the error lists each reason.
* `profile_id` selects the profile for `mode = "profile"` and `mode = "initial_estimates"` (the first profile of the data by default). A selected profile that cannot be fitted stops the call with the reason (`ALL_EXCLUDED` for one with every row excluded) and never fits a different subject in its place. The FIM article has a worked example.
* The route check of `opnca()`, `opnca_tensors()`, `opnca_bioequivalence()`, `screen_outliers()`, `opnca_morphometry()` and `opnca_fim()` reads each profile's earliest retained row, so an excluded earliest row with a blank route no longer blocks a retained profile.
* Core (opnca 0.3.1): the shared batch builder reads a profile's dose, route, infusion duration and interval from its first retained row instead of its earliest row, and accepts a blank dose, duration, interval, LLOQ or concentration on an excluded row. A profile with every row excluded has the status `insufficient_data` and the flag `no_quantifiable_observation` in both engines. `screen_outliers()` and `opnca_morphometry()` leave such a profile out of the cohort, with a note in the outlier result, and `opnca_bioequivalence()` leaves it out and lists it in `excluded_profiles`. The period, treatment and sequence of a BE profile come from its first retained row, so an excluded row can no longer define a period. A profile with no excluded rows is read exactly as before, and an `opnca()` result for it is unchanged.
* App: the FIM view passes the Excluded column to `opnca_fim()` itself instead of dropping the rows first, and the generated R code is `opnca_fim(..., excluded = "<column>")` with `profile_id` for a single subject. The profile chart draws excluded points as crosses and omitted predose points as open diamonds, and the result lists what was left out and which subjects were skipped, with the reason. The data checks read retained rows only for the route, dose, usable concentrations and duplicate times, and report a profile with every row excluded once, as information. The checks response gains `n_profiles_excluded` in its summary.
* Which functions take which table is documented in the data format article: dose proportionality, the metabolite tools, C-QTc and sampling design need a metric, QTc or prior-scenario table, not concentration-time rows, and the saturable unbound mode of `opnca_metabolite()` takes time and concentration rows without a row-state mapping.

## Linux binaries (#61)

* Each release now publishes prebuilt Linux binaries for R 4.6, `opnca_<version>_R4.6_linux-x86_64.tar.gz` and `opnca_<version>_R4.6_linux-arm64.tar.gz`, built on Ubuntu 24.04, so a user on a cloud VM can install opnca with no Rust toolchain, no C compiler and no root. Each has a `BUILD-INFO.txt` and an entry in `manifest.json` with `platform: "linux"`, `arch`, `r_minor` and `glibc_min`, and is covered by `SHA256SUMS`.
* `glibc_min` is the highest `GLIBC_` symbol version in the binary's `opnca.so`. The release fails if it is above 2.39, and if `opnca.so` needs any shared library other than glibc, libstdc++, libgcc and R itself. `.github/scripts/linux-so-check.sh` does both checks, at build time and again on the installed library.
* A verify job installs each Linux binary as a non-root user with Cargo and `rustc` removed from `PATH`, and runs the same smoke test as on macOS and Windows. A Linux binary that does not build or verify blocks the whole release, as on the other platforms.
* `make-manifest.R` recognises a binary by its release name, because a Linux binary is a `.tar.gz` like the source packages and was previously classified as a source package.

# opnca 0.3.2

## Leave the caption off the formatted tables (#59)

* The formatted table of each saved table, `results/tables/<id>.rds`, no longer has a flextable caption. A caption put a paragraph between a reportifyr `{rpfy}:<file>.rds` placeholder and the table, so the placeholder was never filled and the render stopped. A report supplies its own caption through its caption shortcode. The title and any caption text stay in `artifacts.json` (`title`, `caption`); the body, header labels, merged group labels and footnotes of the table, the CSV files and replay are unchanged.

# opnca 0.3.1

## Conditional fieldsets take the width of the form

* Fix: a whole conditional fieldset (the Bioequivalence custom design builder, the joint test and the bootstrap and sensitivity groups) inherited the size of a single conditional field, a column of 12 to 20rem, so it sat in a narrow strip about a third of the form wide with its fields stacked. A conditional fieldset now takes the full row; the small conditional fields inside forms (such as the FIM sigma inputs) keep their size. The Bioequivalence screenshots are regenerated.

## Say whether a saved file shows subject identifiers (#58)

* Every entry of `artifacts.json` has a new field, `identifies_subjects`, which says whether the saved file itself shows subject or profile identifiers: a table with an ID column or rows labelled by ID, or a figure whose legend, labels or panel titles name a profile. It is not `subject_level`, which says the rows or marks are per subject whether or not the file says whose they are. The boxplots have one mark per profile and name nobody, so they are `subject_level: true` and `identifies_subjects: false`. A publisher can decide from the manifest alone whether a file can go into a report without exposing subject identifiers.
* `true`: the profile figures (all profiles, one profile, the overlay and the grid), the long and wide parameter tables, the per-subject dose-proportionality observations, the bioequivalence sensitivity table (it lists samples by profile) and the review figures of one profile or subject (outliers, morphometry, Fisher information). `false`: the mean figure and table, the summaries, the boxplots, the dose-proportionality power, dose-normalised and elasticity figures (subject names there are hover text, which is not in a saved image), the dose-proportionality estimates, cohort and elasticity tables, and the bioequivalence tables and forest plot. A figure the catalogue does not know is `true`. `analysis.R` and `analysis-record.json` are `true` when the run excluded observations, because both list the excluded profiles.
* The shipped schema `schemas/opnca-artifacts-v2.schema.json` requires and describes the field, and says how it differs from `subject_level`. This is an additive change within schema version 2: producers write the field, and a reader of the earlier version 2 files that ignores unknown fields still works. A manifest written before this release does not validate against the new schema.
* A registered export view must now say `identifies_subjects` for each table it contributes, as it says `subject_level`.

## Honour guess_roles = FALSE on the server and in the Bioequivalence view (#57)

* With `guess_roles = FALSE` (`--no-guess-roles`), the analysis routes refuse a request that omits a column role instead of filling in `USUBJID`, `ACTUAL_TIME` and the other defaults. They answer 400 `ROLE_REQUIRED` and name the roles that are not set. This covers calculate, the terminal fit, the outlier screening (and its job), Fisher information, morphometry, dose proportionality, bioequivalence and the bioequivalence design route. `id`, `time`, `concentration` and `route` must name a column; `dose` must be in the request but may be blank, the page's explicit "no dose column". A session that guesses behaves exactly as before.
* Under `guess_roles = FALSE` the Bioequivalence view leaves period, treatment, sequence and subject unselected and cannot run until period and treatment are chosen, and the dose proportionality view starts each column on "choose the column" instead of the first column in the data.
* The preset `mapping` takes `period`, `treatment` and `sequence`, validated as single column names of the data. They open selected in the Bioequivalence view, which gives a launcher a way to satisfy the new requirement.
* Fix: the bioequivalence route answered 500 when the server was started with `opnca::opnca_serve()` in a process that had not attached the package (for example `Rscript -e 'opnca::opnca_serve(...)'`), because the `units = opnca_units()` default of `opnca_bioequivalence()` was evaluated outside the package. The defaults of the bioequivalence, dose proportionality and outlier routes are now evaluated in the package.

## Launcher-declared unit labels (#56)

* The preset `mapping` of `opnca_serve()` takes an optional `units` key, `list(concentration = , time = , dose = )`, validated like `opnca_units()` (exactly those three names, the same label rules). A missing, extra or invalid key stops the launch with a message that names it. The labels are metadata: nothing is converted, inferred from column names or values, or rescaled.
* In a session with preset units, the Data view shows the three fields filled and read-only, marked "set by the launcher" at each field, and hides "Restore the defaults". The public config (`GET api/v1/meta`) carries `units` and `units_source`.
* Every route that takes `units` (calculate, the terminal fit, outliers, morphometry and bioequivalence) uses the preset labels. A request whose `units` differ is refused with 400 `UNITS_LOCKED`, never silently overridden; the bioequivalence design and dose proportionality routes, which take no labels, refuse a differing `units` the same way. An invalid label is 400 `INVALID_UNITS` on every route, and `analysis/calculate` now returns it instead of 422 `CALCULATION_FAILED`.
* New `require_explicit_units` argument (`--require-explicit-units`): the session never falls back to the default labels without saying so. Unless the preset declares them, the page starts with empty fields and Run analysis waits until they are typed, and a request without `units` is refused with 400 `SETTINGS_REQUIRED` (or `UNITS_REQUIRED` when only the labels are missing). A save is refused while the run holds the implicit defaults. `require_explicit_settings` now includes this requirement, as it includes the BLQ rules, so a launcher that uses it and declares no labels is asked for them.
* `effective_settings.units_source` (`"preset"`, `"page"` or `"default"`) is recorded next to `effective_settings.units` in `analysis-record.json` and in the save response. Estimates and `plan_hash` match a run with the default labels on the same data, and a preset without `units` behaves as in 0.3.0.
* Fix: typing unit labels with browser storage off (`--no-persist-mapping`) no longer loses them when the Data view refreshes after an exclusion.

# opnca 0.3.0

## Bioequivalence view in the app (#33)

* The app has a **Bioequivalence** view for `opnca_bioequivalence()` (`POST api/v1/analysis/bioequivalence`, run in the server process because every option takes a fraction of a second). It takes the concentration-time columns, the optional LLOQ, BLQ, missing and excluded columns, the BLQ rules and the unit labels from the Data and Analyze views, so the exposure comes from the same path as the NCA results, and adds the period and treatment columns (and optionally a sequence and a subject column), the design, the metrics, the limits, alpha, the difference-from-zero alpha, the joint test, the wild bootstrap (replicates up to 100000, and the seed), the sensitivity analysis, the AUC integration rule, the missing-sample rule, the IV-bolus time-zero rule and the engine. Every argument starts at the default of the function. The form states the restrictions of the function before anything is sent: a design that does not fit the data, the joint test, the bootstrap and the sensitivity analysis with a custom design, the bootstrap and the sensitivity analysis outside the 2x2 design, multiple imputation, and an alpha or limits that cannot be right. The R code below the form is the call that runs. The bundled `be_2x2_sample.csv` is in the demo chooser and opens the view.
* The Design section reads the study from the data (`POST api/v1/analysis/bioequivalence/design`): the orders of treatments across periods, the treatment codes, subjects with missing periods or two treatments in one period, and which of the four built-in designs the layout fits. Choosing **Custom design** drafts a design from the orders found in the data, and the draft can be edited (treatments, reference, test treatments, sequences). The form states how many subjects follow each sequence and refuses a design that leaves subjects without one. The design is written to a design file for the run, and the generated R code writes the same file and passes it as `design_file`.
* Results come only from the returned object: a decision card per metric (ratio, interval, limits, the decision returned, the TOST p-value, and the difference-from-zero interval kept apart), the joint test and bootstrap cards, a forest plot of the ratios and intervals against the limits with the bootstrap interval beside it, and tables for the summary, the joint test, the bootstrap, the sensitivity and the design file. The tables are published to the Export view and are saved with the settings. A value the core does not compute is returned as missing with the reason and shown as not available. The TOST p-value is such a value for the parallel and 2x4 designs and for any run on the reference engine except the Williams and custom designs, where the core reports a fixed placeholder; the decision of those runs rests on the confidence interval. A reference-scaled result that does not apply is missing, not a failed test.
* Numbers in the app's JSON responses are no longer rounded to four decimals. A TOST p-value of 0.00004 reached the page as 0.
* The documentation lists Bioequivalence among the views, and the vignette no longer lists it under the features that are not available. Concentration-QTc, metabolite and sampling-design views remain planned in #34, #35 and #36.

## Clearer Outliers controls and counts, and a shared form pattern (#55)

* Outliers: the row of numbered chips is now a **Checks to run** list. Each check has a plain name, a one-sentence description and what it can do, with the level only as secondary text ("Level 1 · marks points"). The three flagging checks (unusual points, unusual profile shapes, extreme parameters) are separate from the two informational analyses (leave-one-time-out influence and cohort influence), which never flag or exclude anything. The setup and result cards use the same names.
* Every statistical rule behind the point and parameter checks (z-score, median-based, box-plot fences, Dixon, Grubbs and the sharp-bend check) has an explicit **On/Off** switch. The threshold is shown only while the rule is on, and its value is kept while it is off, so switching back on needs no retyping. Off is the `NULL` rule of `point_outlier_rules()` in the request and in the generated R code, never a large threshold; the defaults equal `point_outlier_rules()`. The bend check says at its own control that it looks at one profile at a time with a threshold in concentration units, so it depends on dose and scale and grouping does not change it.
* **Compare within** passes the Data view's grouping view (Dose, Route, a declared column or a combination) to `screen_outliers(group_by = )`, the grouped screening added in the previous release of the core (opnca#72). The default, None, is the pooled screen. A view the data cannot support stays in the list but is disabled with the Data view's reason. The request, the generated R code and the result all carry the choice. The server accepts `group_by` on `/api/v1/analysis/outliers` and the outlier job, refuses an unknown column, passes on the core's message for an unusable one, and returns `strata`, `strata_status` and `meta` with the five tables (additive).
* The headline cards count **distinct** flagged points and profiles, not rule hits: a point that trips three rules is one flagged point, and the number of rule hits is stated beside it and stays as the rows of the detail table (renamed **Point rule hits**). The informational cards say what their numbers mean. A line above the results states what was compared (with the group sizes), which checks ran, which rules were on and what was not screened, and says that flags are not exclusions. A group that was not screened is explained, never shown as a clean one. A **Groups** table lists every check and group with its status. Exclusion actions are keyed to the same observation and profile identity as before, and nothing is excluded without pressing a button.
* New shared form controls, `inst/www/form-kit.js`: optional numbers with an On/Off switch, settings that apply only to one choice (disabled, dashed and explained while inactive), labels and help at the field rather than in a tooltip, field-level validation with an error summary that links to each field, and a failed run that leaves what was typed untouched. Outliers uses all of them; **FIM** shows only the sigma fields that belong to the chosen error model and marks the others inactive; **Morphometry** gives each assay and prior value its meaning and unit at the field, with a short explanation for the advanced ones; **Dose proportionality** explains the strict and liberal limits and alpha together in a sentence that follows the fields, and checks them together (alpha below 0.5, upper above lower, the liberal limits enclosing the strict ones, minimum dose below maximum dose). A blank value in these forms is now an error instead of silently becoming a default. The top of `form-kit.js` says how Analyze and the Data view's grouping should follow.
* Fix: an Off rule in the Outliers request used to be dropped when the server built the rules, so `point_outlier_rules()` fell back to its default and the rule ran anyway. It is now kept as `NULL`.
* The Outliers and tool-form screenshots are regenerated, a grouped-outliers screenshot is added, and the app article and the interactive-app vignette describe the new controls (the stale "Apply to dataset" wording is gone).

## Compare outliers within groups (opnca#72, #55)

* `screen_outliers()` has a `group_by` argument. With the default `NULL` every profile is compared with every other, as before, and the result has exactly its previous structure. With one or more columns of `data` (for example `group_by = "DOSE"`, or `c("COHORT", "ARM")` for the cohort-by-arm cells; names relabel a column, as in `opnca()`), the cohort-relative checks (Tier 1 point fences, Tier 2 trajectory shape, Tier 3 parameter fences and the Tier 5 cohort bias sensitivity) are fitted separately within each group, with the same actual sampling times and observation masks. Each value must be constant within a profile (the core's validation names the profile), `NA` is its own `(missing)` group with a message, and the profile identity of every row is unchanged, so exclusions key to the same profile as in a pooled run.
* The tier tables gain `stratum` and `stratum_n_profiles` columns (and `stratum_status` on the trajectory and bias tables), and the result has two new elements: `strata` (each group and its profile count) and `strata_status` (one row per tier, metric and group: whether it was fitted, with the trajectory cutoff, the parameter mean and SD or the cohort mean). A group with fewer than 3 profiles is reported as not screened for trajectory shape (its profiles have an `NA` distance and no flag), a group with fewer than 2 profiles or with a non-positive geometric-mean exposure is reported as not computed for the cohort bias, and none is ever pooled into another group or stops the other groups. `print()` names the groups, lists what was not screened, and says how many distinct points were flagged out of how many rule triggers.
* Kinetic curvature (`max_curvature`) and the leave-one-timepoint-out sensitivity are within-profile and are not changed by grouping. Curvature keeps its raw-scale threshold, which is dose/scale sensitive: use `scale = "log"` for dose-ranging data, or `max_curvature = NULL` to turn the rule off.
* The vendored core crates are re-synced from opnca at the commit recorded in `src/rust/UPSTREAM` (stratified outlier operators for the tensor and the independent reference engine, `ProfileGroups::stratum_map`, and the Tier 2 cutoff fix: the reference engine now uses the same interpolated quantile as the tensor engine, so the two engines agree for any number of profiles and any `trajectory_quantile`).

## Self-describing saved runs, dose proportionality and formatted tables (#54)

* `artifacts.json` is now schema version 2, an additive change: each entry keeps `path`, `media_type`, `bytes` and `sha256` and gains `id`, `title`, `kind` (`table`, `figure`, `script` or `record`), `format`, `analysis`, `grouping_view`, `subject_level`, `settings` and `replay`. `settings` is a JSON pointer into `analysis-record.json` (for example `/mean_profiles`) to the choices that made the file; a pointer to a block that the run did not save is `null`, so every pointer resolves. `replay` is `{"reproduced": true, "file": "replay/..."}` or `{"reproduced": false, "reason": "..."}`, so a tool can say which files `analysis.R` checks. A table lists its `columns` (name, label and unit, with the unit taken from the column name or the run's declared labels), a `caption` and a `footnote`; a figure names the `table` that holds its data. The top level adds `schema_version`, `opnca_version`, `record` and `flextable`. The schema is installed as `schemas/opnca-artifacts-v2.schema.json` (`system.file("schemas", package = "opnca")`). The `COMPLETE` marker still hashes the one `artifacts.json`, and readers of version 1 keep working.
* An export registry, `R/app-export-registry.R`, is now the one place where an analysis view declares what a saved run holds for it: its tables (data, title, whether rows are per subject, the settings that made them, and the `analysis.R` code that replays them or the reason it cannot), its `analysis.R` preamble and its block of `analysis-record.json`. The save route, the generated `analysis.R` and `artifacts.json` are all built from it, so a new view gets saving, describing and replay by registering. A save with a file that nothing describes is refused and writes nothing. The parameter tables, the grouped summaries and the mean concentration-time table are registered with unchanged file names and unchanged CSV contents.
* Dose proportionality can be saved. The dose-proportionality route keeps its last result when the session has an `output_dir`, with a fingerprint of the data it ran on. A save holds `results/dose-proportionality-estimates.csv` (one row per estimate, with a note giving the reason when an estimate is not a number), `-cohorts.csv`, `-elasticity-segments.csv` and `-observations.csv` (per subject), records the settings in a `dose_proportionality` block of `analysis-record.json`, and `analysis.R` repeats `opnca_dose_proportionality()` with those settings and writes the same tables to `replay/`. A result from before the data changed is left out, and the save response lists a note saying so. The saved dose-proportionality figures carry readable titles and point to their table.
* When the flextable package is installed (a suggested dependency), every table is also saved as a formatted flextable, `results/tables/<id>.rds`, built from the same data frame as the CSV: header labels with units, merged group labels, a caption, footnotes and the digits shown differ, the values do not. The CSV stays the authority and the replayed table; the manifest marks each `.rds` with `derived_from`. Without flextable only the CSVs are written and `flextable.written` is `false`, with the reason.
* Figures are described from a catalog on the server that matches the page's own (a test keeps the two in step). A figure that the catalog does not know is still described, from its name, and is treated as subject-level.

## Research-use notice in generated scripts (#53)

* The `analysis.R` saved by the app's "Save to run folder" now states in its header, after the version line, that it is for research use only and has not been validated for clinical or regulatory decisions, the same statement the package documentation makes. The script that the Export view builds in the browser for a session without a run folder carries the identical line. It is a comment, so a replay gives the same results as before, and a script saved by an earlier version still replays to the same tables.

## Caller-declared unit labels (#32)

* New `opnca_units(concentration = "ng/mL", time = "h", dose = "mg")` declares the labels printed beside results, and a `units = opnca_units()` argument on `opnca()`, `opnca_tensors()` (and so `write_opnca_tensors()`), `screen_outliers()`, `opnca_bioequivalence()`, `validate_engines()` and `opnca_morphometry()`. `terminal_candidates()` reuses the fit's labels. Labels only: nothing is converted or rescaled, nothing is inferred from column names, values, R classes or unit columns such as `PCSTRESU`, and a dataset must use one consistent unit per role. The defaults reproduce the previous `ng/mL`, `h` and `mg`, and calls without `units` behave as before.
* A label is a single string: trimmed, not empty, no control characters or newlines, at most 64 characters, with case and Unicode such as `µg/L` kept. A plain list is accepted only if it names exactly `concentration`, `time` and `dose`; positional, partial or extra elements are rejected. Invalid labels fail in R before the Rust call, with a message naming the label, and the Rust bridge validates them again with the core's rule.
* Derived labels are composed by the core from the three labels (Cmax `C`, AUC `C*T`, lambda-z `1/T`, clearance `D/(C*T)`, volume `D/C`, dose-normalised Cmax `C/D`, and so on). Changing only the labels leaves every estimate and `plan_hash` unchanged and changes `input_hash`. Tensor, rolling-reference and refit-reference engines, chunked runs, censored-lognormal rows and multiple-imputation rows all carry the same labels, and `summary()` still keeps rows with different labels apart. `opnca_tensors()` records the labels in `metadata$units`, its print method and the written manifest.
* App: the Data view has a Unit labels section (three text inputs, defaulting to the current labels, remembered per dataset). The labels travel with every calculation, terminal-fit, outlier and morphometry request, appear in the Analyze view's generated code (`units = opnca_units(...)`, only when they differ from the defaults), in the saved `analysis.R` (written out like every other option) and `analysis-record.json`, and in chart axis titles once changed.
* The vendored core crates are re-synced from opnca at the commit recorded in `src/rust/UPSTREAM` (shared `UnitSpecification` validation, `batch_from_columns_with_units`, `unit_for` labels for `C0`, `Tlag` and `AucPartial`).

# opnca 0.2.9

## Release workflow skips its verify jobs when nothing is built

* Fix: a push to `main` whose `VERSION` is not ahead of the latest published tag builds and publishes nothing (the guard says to bump `VERSION`), but the three verify jobs that download the `source-packages` artifact (the offline vendored install, the build on the minimum Rust, and `R CMD check` of the vendored tarball) ran anyway and failed with "Artifact not found for name: source-packages", so the run was red although nothing was wrong. They now carry the same `build == 'true'` condition as the binary jobs, and a run that builds nothing ends green.

## Mean concentration-time figure in saved runs (#50)

* A save writes `results/figures/mean-linear.<fmt>` and `mean-log.<fmt>`, and the table behind them, `results/opnca-mean-profiles.csv` (grouping view, group, time, `n`, `n_blq_substituted`, `n_stat`, mean, spread, lower, upper). Both are listed in `artifacts.json`, and `analysis-record.json` gains a `mean_profiles` block: the time basis and column, the statistic, the error measure and how its bounds are defined, the grouping view, the BLQ rules applied (with how many values were substituted) and the file. The record's `figures` lists the images. `analysis.R` carries the function that built the table, recomputes it into `replay/opnca-mean-profiles.csv` and the replay matches the saved file to 1e-10. A save without mean figures is unchanged.
* The summary is computed in R, new `POST api/v1/dataset/mean-profiles` (the calculate request plus `time_basis`, `statistic`, `error` and `grouping_view`), from `opnca_tensors(stage = "prepared")`, so the BLQ and missingness rules and the exclusions are the run's own and nothing is reimplemented in the browser. It is an observed-only, conventional summary whatever BLQ method the parameters used, and the record says so. `time_basis` is `actual` (observations with the same actual time, to 9 significant digits) or `nominal` (the mapped nominal time column), has no default, and the route answers 400 `MEAN_SETTINGS_REQUIRED` without it. The statistic is `arithmetic` (default) or `geometric` (positive values only; bounds are the mean divided and multiplied by the geometric SD or SE), the error `sd` (default), `se` or `none`.
* In the app, the Results mean chart now draws this table instead of bucketing the points in the browser, so the chart and the saved figure agree, and honours the BLQ rules, which the old chart ignored. Time basis, statistic and error are chosen beside the chart and in the Export view (one shared set). The time basis starts on "choose...": the chart says what to choose, a download is refused, and the Save box refuses the save with the reason, or you untick the mean figures there.
* The figure limit of a save is 32 (was 8).
* Fix: the Results grid pager (Prev / Next) was shown under every profile plot, including the overlay and the mean, because its `display` rule overrode the `hidden` attribute. It now appears only when the grid has more than one page. The plot-type button reads "Mean" rather than "Mean ± SD", since the error bars are now a choice.

## Export any figure from where it is drawn (#50)

* Every chart the app draws has an **Export figure** control beside it (PNG or SVG, 1000 x 600 at 2x, dark on white whatever the app theme): Profiles (overview and the single profile with its terminal fit), Results (overlay, mean, grid page, boxplots), Outliers, Morphometry, Fisher information (cohort, profile, subject winners, both Compare models charts) and Dose proportionality (three charts). The file is the chart as it is on screen: the same grouping, axis, selection and page.
* The Export view's figure list gains the mean concentration-time figure and every figure drawn in the session (one not drawn yet is listed as such and cannot be chosen). A Save box checklist adds any of the drawn figures to a saved run as `results/figures/fig-<name>`.
* Implementation: `plotTheme.draw(el, traces, layout, { figure: id })` caches a figure's spec and adds the control (`inst/www/figure-export.js`); the off-screen publication render moved there from the Export view, with every axis, the legend and annotations forced to dark ink.

## Preset exclusions kept when excluding in the app (#49)

* Fix: the first exclusion made inside the app created `OPNCA_EXCLUDED` as an all-`FALSE` column, and the Data view then pointed the `excluded` role at it, so every row the launcher had excluded before the session (the preset's `excluded` role, such as opncafyr's `NCA_EXCLUDED`) dropped out of the next calculation, `export/save` and `analysis.R`. `POST api/v1/dataset/exclude` now seeds `OPNCA_EXCLUDED` from the mapped `excluded` column (the request's `excluded`, else the preset's when the data is the launched file; `NA` counts as not excluded) and marks those rows with the source `mapping` in `OPNCA_EXCLUDED_BY`. The Profiles and Outliers views send the column they have mapped.
* An in-app action never undoes a preset exclusion: restoring a point or profile, and excluding it again, leave `mapping` rows as they are, and the response reports how many rows were `not_restorable`. The ledger shows them as "set before the session" with no Restore button. Restore all clears the app's own columns and the preset's column is the mapping again. A session without a mapped `excluded` column behaves as before.
* `analysis-record.json` keeps `mapping.excluded` as the original column, lists both sources in `exclusions.by_source` and `exclusions.observations`, and gains `exclusions.mapped_column`. The saved `analysis.R` (and the Profiles view's R code) rebuilds `OPNCA_EXCLUDED` from that column plus only the in-app (id, time) pairs, so a replay agrees with the session even when two rows share a key. The replay of a run with a preset column and one in-app exclusion reproduces the saved tables to 1e-10.

# opnca 0.2.8

## Complete shutdown response (#47)

* Fix: `POST api/v1/shutdown` could answer `202` and then close the connection with the body unread (curl exit 18). The server stopped in the same service cycle that ran the handler, before httpuv had written the response. It now stops about 0.3 s later, after at least one further cycle has sent it, so a client always receives the whole JSON body and `{"stopping": true}`. The process still exits within about a second or two. SIGINT and SIGTERM are unchanged. Measured on macOS with 40 launches each, 23 shutdowns were cut off before the change and none after; `OPNCA_SHUTDOWN_LOOPS=100` runs that count in the test suite.

## macOS binaries load on every macOS that R supports (#45)

* Fix: the release workflow set no `MACOSX_DEPLOYMENT_TARGET`, so the macOS binaries were built for the runner's own macOS (`libs/opnca.so` declared `minos 15.0`), and `library(opnca)` could not load them on macOS 13 or 14, which CRAN's R 4.6 supports. The macOS builds now read the minimum from R's own `libR.dylib` and build with it, so a newer R raises it without an edit to the workflow.
* The release fails if the `opnca.so` inside a macOS asset needs a newer macOS than R does, and the verify job repeats the check on the installed library.
* `BUILD-INFO.txt` records `macos_min` and `macos_r_min`, and each macOS entry of `manifest.json` carries `macos_min`, so a consumer can tell before installing whether a binary suits their machine. `schema_version` stays 1, since the field is additive. The manifest script refuses a macOS binary without it. The install article describes both.

## Safer saves into a run folder (#46)

* `opnca_serve()` saves hold an exclusive lock on the run folder (an atomic `.opnca-save.lock` directory, with no new dependency). Two sessions saving into one `output_dir` at the same moment used to both pass the "already saved?" check, and one could delete the other's staging folder or move its files between the other's renames, leaving a `COMPLETE` marker beside a mix of both saves' files. A save that finds the lock held is refused with 409 `SAVE_IN_PROGRESS` and can be tried again. A lock older than ten minutes belongs to a killed save and is taken over. With two real processes, the loser failed every time before, with the winner's `analysis.R` replaced by the loser's, and after the change exactly one saves.
* Staging folders are named `.staging-<pid>-<random>`. A save removes its own and any older than ten minutes, and leaves another process's recent one alone, which may be a save in progress.
* Changed: without overwrite, any existing `analysis.R`, `analysis-record.json`, `artifacts.json` or `results/` counts as occupied, where a stray `analysis.R` used to be replaced silently. A folder that holds some of them but no `COMPLETE` marker is refused with the new code 409 `INCOMPLETE_SAVE`, which names what is there and how to recover (remove those files, or choose to replace the run where that is allowed). It used to be `ALREADY_SAVED`, so a crashed save was refused for good as "already saved" although nothing had been saved. `ALREADY_SAVED` now means a `COMPLETE` marker exists.

## Launcher sessions that choose nothing, continued (#46)

* `opnca_serve()` gains `require_explicit_settings` (`serve.R`: `--require-explicit-settings`). It requires everything `require_blq_rules` requires and also the BLQ method: the method select starts on "choose..." unless the preset `mapping` supplies `blq_method`, Run analysis waits for it, and the calculation and the profile viewer's terminal fit answer 400 `SETTINGS_REQUIRED`, naming what is unset. The saved script and record state the method even when it is `"conventional"`. `require_blq_rules` on its own is unchanged and still lets `blq_method` default, so a launcher that presets only the three rules keeps working.
* `opnca_serve()` gains `guess_roles` (`serve.R`: `--no-guess-roles`). With `FALSE`, no role is guessed from column names: a role the preset or the user has not chosen starts empty and is shown as "choose a column...", the LLOQ, BLQ and missing flag columns included. A required role that had no column used to show the first column of the data in its select, which the other views then read as the mapping; with guessing off it shows the empty choice.
* Changed, for every session: a numeric BLQ or missing flag column that holds a number other than 0 or 1 is an error in the data check and in the calculation, since `as.logical(2)` is `TRUE` and a 2 would silently mean "BLQ". Logical and 0/1 columns are unchanged. `opnca()` itself still reads flags with `as.logical()`.
* The outlier screening takes the three BLQ rules but never received them, so a session that required an explicit choice ran it on `screen_outliers()`'s defaults. It now answers 400 until the rules are chosen (the Outliers view takes them from the Analyze view and says so) and runs with the ones chosen. The Fisher information, morphometry and dose proportionality analyses have no BLQ rule or method argument, so they are not gated; `?opnca_serve` says why.

## What a saved run states (#46)

* `analysis-record.json` gains `effective_settings`: every argument `opnca()` was called with, defaults filled in and choices resolved, taken from the fit's own record. The integration rule, missingness policy, `iv_bolus_c0`, `aumc_linear_rule`, imputation and BLQ models and the full terminal-phase rules were in neither the record nor the script before, so a methods section could not be written from the record and a later change to a default of `opnca()` would have been invisible. `settings` is kept as the short form.
* Changed: the saved `analysis.R` passes all of those options explicitly instead of only the ones that differ from the defaults. Re-running the call as written rebuilds the identical arguments, and the replay still reproduces the saved tables. The Analyze view's code is unchanged and still shows only what differs.

# opnca 0.2.7

## Launcher security (#40)

* `opnca_serve()` gains `api_token` (and `serve.R` gains `--api-token-env VAR`, which keeps the secret out of the command line). When it is set, every `api/v1/*` route except `GET api/v1/health` requires the header `X-Opnca-Api-Token` (compared in constant time) and answers 403 `{"code": "FORBIDDEN"}` without it; the page and its static files stay open, and so does the readiness probe. The browser front end never holds the token: a supervising proxy adds the header to the requests it forwards, so `opnca_app()` in the RStudio and Positron Viewer pane is unaffected. The token is not part of `api/v1/meta`.
* **Fix:** a web page open in another tab could change a running session. A form POST or `no-cors` fetch with a urlencoded, multipart or `text/plain` body needs no CORS preflight and carries a `Host` header that passes the check, so it could add exclusions or start analyses. Every `opnca_app()` and `opnca_serve()` server now answers 403 to a request that is not a `GET`, `HEAD` or `OPTIONS` and that the browser labelled `Sec-Fetch-Site: cross-site`, with or without a token. The Viewer pane, a plain browser tab and same-origin proxies send `same-origin` or `none` and are not affected.
* **Fix:** `allowed_hosts` given as a value that names no host (`""`, `","`, `character(0)`) fell back to auto-detection from `RSTUDIO_PROXY_PATH` or `VSCODE_PROXY_URI`, which can accept any `Host`. It is now an error. A non-empty `allowed_hosts` was never widened by those variables, and a test now pins that.

## Immutable saved runs (#41)

* `opnca_serve()` gains `allow_overwrite` (default `TRUE`; `serve.R` gains `--no-overwrite`). With `FALSE`, a run saved to `output_dir` (its `COMPLETE` file exists) cannot be replaced by the session: `api/v1/meta` `config` carries `allow_overwrite`, the Export view does not render **Replace a run already saved in this folder**, a request with `overwrite: true` gets 409 `ALREADY_SAVED` ("This run is already saved; start a new run to change it.") and the saved files are not touched, and after a successful save the Export view keeps **Save to run folder** disabled for that run. An unfinished `results/` folder is refused the same way. Default behavior is unchanged.

## Launcher sessions choose nothing for the user (#42)

* `opnca_serve()` gains `require_blq_rules` (`serve.R`: `--require-blq-rules`). When set, the three BLQ rule selects on the Analyze view start on "choose..." unless the preset `mapping` supplies them (and are shown even when no BLQ or LLOQ column is mapped), **Run analysis** stays disabled until all three are set, `POST api/v1/analysis/calculate` and the profile viewer's terminal fit answer 400 `BLQ_RULES_REQUIRED` until then, and the generated code and `analysis-record.json` always state all three. `opnca()`'s defaults are unchanged and so is a session without the option. Only the page fills the rules in from the preset: an API client that sends no rules gets the 400 even when the preset names them, so it must send the rules it wants.
* The preset `mapping` accepts `blq_method` (`"conventional"` or `"censored_lognormal"`, the values of `blq_model()`). The Analyze view opens with it, and it reaches the calculation, the generated code and `settings` of the analysis record.
* **Fix:** the Data view no longer guesses `NTIM` or `NRRLT` as the actual time. They are nominal times, so a dataset without `ACTUAL_TIME`, `TIME` or `ARRLT` used to run on scheduled times without saying so; it now leaves the time role to be chosen. `NTIM` (already) and `NRRLT` are guessed as the nominal time.
* The Data view labels roles that were guessed from column names ("Guessed from column names (check them)"), beside the launcher's and remembered ones. Only roles the user chose are remembered in the browser, so a guess is no longer shown as "remembered" on the next load.

## Data check for BLQ and missing flag columns (#42)

* **Changed, for every session** (`opnca_app()` as well as `opnca_serve()`): the data check for a mapped BLQ or missing flag column now treats a blank or `NA` value as an error, as `opnca()` does (it stops with "state masks require TRUE or FALSE"), where it used to pass them and let the analysis fail later. A column like `c(TRUE, NA, FALSE)` or an ADaM `BLQFL` of `"Y"` and `""` is therefore blocked at the Data view. The message names the column and the fix (a logical or 0/1 column is required; for `"Y"`/`""`, `df$BLQFL <- df$BLQFL == "Y"`, then map the new column). No other value is converted.

## Release (#43)

* **Fix:** the release workflow could overwrite a published release. A push to `main` that did not bump `VERSION` re-tagged the released version with `git tag -f`, force-pushed the tag and replaced its assets (`--clobber`). A published version is now immutable: such a push releases nothing and the run says why, the metadata-sync commit no longer folds new NEWS into a released section, and the publish job only ever creates a release (it fails if one exists). To ship changes, bump `VERSION`. GitHub's "immutable releases" repository setting enforces the same server-side but needs admin rights.
* **Changed:** the Windows binary is now named `opnca_<version>_R<minor>_windows-x86_64.zip`, like the macOS ones, so a second R minor or another architecture cannot collide (release asset names must be unique). `install.packages()` still takes the package name from a Windows zip's file name, so install a copy named `opnca_<version>.zip`; renv's cellar needs the same name (`<cellar>/opnca/opnca_<version>.tgz` or `.zip`). The release smoke test now installs such a renamed copy. Choose assets from `manifest.json` (`kind`, `platform`, `arch`, `r_minor`), not by file name.
* `manifest.json` gains a top-level `schema_version` (1), the `source_commit` every binary was built from (the script stops if the binaries disagree with each other or with the checkout), and each binary's full `r_version` (it already had `r_minor`).
* The release workflow now builds the vendored package on exactly Rust 1.87.0, the `rustc` the package declares, and runs `R CMD check` on the vendored tarball with warnings as errors. Both must pass before anything is published. The check found the remaining non-ASCII warning in the grouping labels (`R/app-grouping.R`), now written as `"\u00d7"`; the strings are unchanged.
* **Fix (documentation):** the documentation of `opnca_serve()` said that on Windows CTRL_C and CTRL_BREAK stop the server in an orderly way with exit status 0, that it is one process, and that `TerminateProcess` releases the port. Measured on Windows with R 4.4, none of that holds as written. `Rscript.exe` is only a launcher: the R process that holds the port is its descendant and has a different process id, the `pid` of the `OPNCA_READY` line, and terminating `Rscript.exe` alone leaves the server running, while terminating that `pid` stops it and frees the port. A CTRL_BREAK event ended the process but with exit status 3221225786 (`STATUS_CONTROL_C_EXIT`), as R does not handle it, and a CTRL_C event did not stop it in the tests made. The token route (`POST api/v1/shutdown`) is the verified orderly stop on Windows, and the help page and "Running under a supervisor" now say all this. Handling CTRL_BREAK in the server is not done here.
* New tests, which also run on Windows where the signal tests are skipped: `opnca_serve(shutdown_token =)` called directly stops through the token route, a server killed through processx releases its port, and terminating the `pid` of the ready line stops the server. Run on a Windows machine (R 4.4.1) they pass.
* "Installing opnca" no longer shows 0.2.5 file names, documents the naming scheme, the manifest fields and a tested renv cellar layout, and says that `BUILD-INFO.txt` (a release asset) is the durable build record, since workflow build logs expire.

# opnca 0.2.6

## Documentation (#16)

* The function reference no longer cites section numbers of the development specification. `terminal_rules()`, `opnca()`, `diagnostics()`, `terminal_candidates()`, `validate_engines()` and `benchmark_opnca()` now state the behavior directly. The wording of two arguments is also corrected: `route_require_identifiable_systemic_volume` only controls whether `vss` is reported (never for extravascular doses, whatever its value), and `engines` of `validate_engines()` and `threads` of `benchmark_opnca()` are accepted but not used. No behavior changed.

## Release packaging (#23, #28)

* Each release now carries a second source package, `opnca_<version>-vendored.tar.gz`, that contains the exact Rust crate sources it needs (`src/rust/vendor.tar.xz`) and installs without network access. When the archive is present, `tools/config.R` builds with `cargo build --locked --offline` and `cargo run --locked --offline` whatever `NOT_CRAN` or `DEBUG` is set to, and stops with a clear message if the archive cannot be read. A missing vendored crate fails the install; it never falls back to crates.io. Without the archive (a development or GitHub install) nothing changes. The package name and version inside both source packages are the same (#23).
* Each release also carries prebuilt binary packages for macOS arm64 and x86_64 (`.tgz`) and Windows x86_64 (`.zip`), for the current R release minor (named `opnca_<version>_R<minor>_<os>-<arch>` on macOS and `opnca_<version>.zip` on Windows, where `install.packages()` takes the package name from the file name), so users without a Rust toolchain, Rtools or Xcode tools can install with `install.packages(<file>, repos = NULL)`. Each binary is smoke-tested (`library(opnca)` and an `opnca()` call) with Cargo and `rustc` removed from `PATH` before it is published, and has a `BUILD-INFO.txt` with the `rustc -vV` output, Cargo version, target, linker and the `Cargo.lock` hash. `SHA256SUMS` and `manifest.json` cover every binary and both source packages, and `THIRD-PARTY-CRATES.tsv` lists the licenses of the bundled crates. The release is published only if every build and check passes (#28).
* New article, "Installing opnca", with the asset choice per platform, the vendored install, the Windows GNU/Rtools and macOS source-build setup, and how maintainers regenerate and audit the vendored archive. `tools/build_release_packages.sh` builds both source packages without touching the working tree.

## Grouping views (#37)

* **Changed:** the app no longer treats the Data view's grouping columns as one full-tuple grouping. The Data view declares **Additional grouping columns** (a searchable list with removable chips; the mapped Dose and Route are not offered because they are built-in views) and a **Grouping views** builder: None, Dose, Route and each additional column are independent views, you can define named **combinations** of two or more columns (for example `ARM × DOSE`, `COHORT × ROUTE`; ordered, deduplicated, never implied), and you choose one **default view** (automatic: Dose when the data have several dose levels, otherwise None). A preview line states what is available and that changing the display grouping does not recalculate anything. A saved selection that no longer fits the data or the mapping is dropped with a visible explanation.
* The Results selector lists every view and switches the parameter table, the Summary, the profile and mean plots, the boxplots and the exported figures together, without calling `opnca()` again, and the results do not become out of date. Every group summary, for every view including Dose and None, is the package's `summary(fit, by = <columns>)` (the browser-side summary path is removed), with the profile, contributing and status counts, `(missing)` groups, and observed-only, model-assisted and imputed estimates kept apart. A Dose or Route that changes within a profile makes its views unavailable with the reason, on both the Data and Results views, instead of grouping by the first value; an additional column that changes within a profile is still a data-check error.
* `POST api/v1/analysis/calculate` accepts `grouping` (`schema_version`, `columns`, `views`, `default_view`), calls `opnca()` once with the union of the columns the usable views need, and returns `views`, `default_view`, `default_fallback`, `summaries` (one per usable view, keyed by view id) and `profile_groups` beside the existing `results`, `summary` and `group_by` (now the union; `summary` is the default view's rows). A request with only `group_by` behaves as before. The data checks report `grouping.eligibility` for Dose, Route and the additional columns, and a `route_varies` check. `opnca_serve(mapping = list(grouping = list(columns, combinations, default_view)))` sets the declaration; an older `group_by` (preset or remembered in the browser) opens as additional columns plus one explicit combination of the whole tuple, as the default view, with a notice.
* The generated R code calls `opnca(..., group_by = <union>)` once and summarises each view with `summary(fit, by = )`. The Summary CSV carries a leading `grouping` column and is named after its view (`opnca-summary-by-<view>-<date>.csv`); the per-profile tables keep every available group column. **Save to run folder** writes one `results/opnca-summary-by-<view>.csv` per usable view (the selected view also as `opnca-summary.csv`), `analysis.R` reproduces them, and `analysis-record.json` gains a `grouping` block (available columns, the union, combinations, every view with its status and file, the default and selected views). Per-profile values and the `plan_hash` and `input_hash` do not depend on the view.

# opnca 0.2.5

## App infrastructure (#24, #25, #26, #27, #29, #30, #31)

* **Fix:** `opnca_app()` failed behind a local reverse proxy such as Posit Workbench or code-server: the page loaded, but every request to the server went to the host root instead of the proxy's prefix, and the proxy's `Host` header was rejected. Requests are now relative to the page, and `opnca_app()` gains `allowed_hosts` (also read from `OPNCA_APP_ALLOWED_HOSTS`) for extra `Host` values to accept; inside Workbench or code-server the platform's own host is accepted without being named. `opnca_app()` also gains `base_path`, for a proxy that exposes the app under a fixed path: the app then answers under that path as well as at `/`, the page carries a matching `<base>` element, and `session$url()` includes the path. The server stays bound to loopback (#24).
* New `opnca_serve()`: the app for a program that supervises it. It runs in the calling process until stopped, reads its dataset from a CSV (read as an uploaded file is) or RDS file, and takes a `label`, a launch `context` (for example the analyte and run id), a preset column `mapping` that the Data view opens with ahead of any remembered mapping, `lock_dataset` (no uploads or demo datasets), `max_upload_bytes`, `base_path`, `allowed_hosts` and `output_dir`. Once listening it prints one `OPNCA_READY {...}` line with the URL, port and process id; `api/v1/health` is the probe. SIGINT and SIGTERM (CTRL_C and CTRL_BREAK on Windows) stop it with exit status 0, and an optional token-protected `POST api/v1/shutdown` does the same on every platform. The script `system.file("scripts", "serve.R", package = "opnca")` takes the same settings as command-line options. The dataset is recorded as a new `"file"` source (base name, path relative to `output_dir`, MD5); `api/v1/meta` and the analysis record carry the label and context, and never an absolute path. `opnca_app()` is unchanged (#25).
* Generated R code for a file-backed session reads the file the app analysed, by its path relative to the run folder, instead of the placeholder `read.csv("your_data.csv")`: `df <- read.csv("input/analysis.csv", stringsAsFactors = FALSE)` (or `readRDS()`), with a comment naming the folder to run from and a `stopifnot(tools::md5sum(...) == ...)` guard that stops a replay against a different file. This covers the Analyze, Morphometry, FIM and Outliers code and the exported script. Demo, upload and `opnca_app(data = )` sessions are unchanged (#27).
* The app's column mapping covers the optional observation roles `opnca()` accepts: nominal time, LLOQ, BLQ flag, missing flag and infusion duration (under **More columns** on the Data view), and the dosing interval as a column as well as a constant. A column is adopted without being chosen only when exactly one conventional name (such as `LLOQ`, `BLQ`, `NOMINAL_TIME`, `INF_DUR`) is present and no other role uses it. When a BLQ flag or LLOQ column is mapped, the Analyze view shows the three BLQ rules (`blq_predose`, `blq_postdose`, `blq_terminal`, defaulting to `opnca()`'s defaults), and the generated call states all three. The roles and rules reach the analysis, the profile viewer's terminal fit, the generated code and the analysis record, and the data checks report a BLQ or missing flag that is not TRUE/FALSE or 1/0, a non-numeric LLOQ, nominal time or duration, an LLOQ that changes within a profile and a BLQ row above its LLOQ. The Morphometry, FIM and Outliers pickers for these roles follow the Data view and are no longer reset on every change. A preset `mapping` given to `opnca_serve()` may set all of them. With none of these roles mapped, results and generated code are unchanged (#29).
* **Fix:** the column mapping remembered in the browser was stored under one key for every dataset, so behind a proxy that serves several sessions from one origin, a mapping confirmed for one dataset was silently applied to the next and could change which column was read as time or concentration. It is now stored per dataset (a key made from the column names and the label), the unscoped key of earlier versions is removed, and the Data view says when a remembered mapping or a launcher's preset filled a role, with **Forget it** to drop the remembered one. `opnca_serve()` gains `persist_mapping` (`FALSE`: nothing is remembered or applied) and `storage_namespace` (a separate key space, such as a run id). The theme stays shared across sessions (#30).
* A session started with `opnca_serve(output_dir = )` can save a complete, replayable run to that folder (**Save to run folder** on the Export view, `POST api/v1/export/save`). The server builds the files from the analysis it holds: `analysis.R` (reads the input by its relative path, recreates the app's exclusions, repeats the `opnca()` call and writes the tables to `replay/`), `analysis-record.json` (with the input's SHA-256 and relative path, the launch context, the package and R versions and the save time), the wide, long and summary CSVs and the figures under `results/`, and `artifacts.json` with each file's size, media type and SHA-256. Files are staged, synced and checked before `results/` is moved into place in one step and a `COMPLETE` marker is written last, so an interrupted save leaves no marker; a saved run is not replaced unless asked. A stale result, a changed input file, a replaced dataset and an oversized or wrong-type figure are refused with a clear error. Running `Rscript analysis.R` from the folder reproduces the saved tables. The browser downloads are unchanged (#26).
* The app has a **Dose proportionality** view for `opnca_dose_proportionality()` (`POST api/v1/analysis/dose-proportionality`, run in the server process since the fit is closed-form). It maps the subject, dose and exposure columns of a one-row-per-subject-and-dose table, exposes every argument with the function's own defaults, shows a copyable call that updates as the form changes, and renders the strict and liberal Hummel decisions side by side (each naming its criterion and limits), the power model, the exposure ratio over the dose range, model adequacy, the observations with the fitted line and a distinct slope-1 reference on log-log axes, dose-normalised exposure by dose, the local slope by dose interval and the full tables, which the Export view can download. Everything shown comes from the returned object, a value returned as `NaN` is shown as not available with the reason, and non-numeric, missing, non-positive or inconsistent inputs are refused with the reason. Results are marked stale when the data, the mapping or a setting changes. `dose_proportionality_sample.csv` is in the demo chooser and opens the view. The rail groups the views as Workflow, Diagnostics (Outliers, Morphometry, FIM) and Statistical analyses. Background jobs now come from one descriptor registry. The bioequivalence view followed in #33; the concentration-QTc, metabolite and unbound PK, and optimal sampling design views are tracked in #34, #35 and #36 (#31).

## Grouping columns and composite identity (#21, core opnca#68)

* `opnca()` gains `group_by`: any number of grouping columns, such as `c("COHORT", "ARM", "DOSE")`, that label each profile without being part of its identity. Their values are returned after `profile_id` (as text), each value must be constant within a profile (otherwise the call stops and names the profile), and a blank or `NA` value is reported as `NA` and forms its own group, with a message. Numbers are written in their shortest exact form, so `10` and `10.0` are one group. A grouping column may also be a role column such as `dose`. The grouping values never reach the engine, so every estimate, `plan_hash` and `input_hash` is unchanged, and output without `group_by` is identical to before.
* `id` accepts several columns, for example `id = c("SIM_ID", "USUBJID")`. `profile_id` is then the composite key built as the MCP server's `PROFILE_KEY` (values joined with `|`, with `|` and backslash escaped), and the identity columns are returned after it. This replaces the documented recipe of building a composite ID by hand and joining the metadata back after the call.
* New `summary()` method for `opnca_fit` (class `opnca_group_summary`): descriptive statistics of every metric by the full combination of the `group_by` columns, or by a subset (`by =`). Each row is specific to one group, metric, estimand, imputation sensitivity variant and unit, so observed-only, model-assisted and multiple-imputation results are never pooled; only `"ok"` results with a finite value contribute, and `n_profiles`, `n_contributing` and the count of every other status are reported. The statistics come from the core's shared implementation (`opnca_io::grouping`), the same as `opnca calculate --group-summary` and the MCP server's grouped summaries.
* The opnca app lets users tick any number of grouping columns on the Data view (superseded by independent grouping views in #37, above). The data checks flag a value that changes within a profile (an error) and profiles without a value (a check); the parameter table, the plots and the boxplots group by the full combination; the Summary tab shows `summary(fit)` for the same call; the generated `opnca()` call carries `group_by` and ends with `summary(fit)`; the CSV exports keep the grouping columns, and the analysis record lists them with the number of groups.
* New example dataset `inst/extdata/grouped_sample.csv` (twelve profiles with `COHORT`, `ARM` and `DOSE`). The crates are re-synced to the core with this change.

* New article, "Using opnca from an AI agent (MCP server)": how runs made through the opnca command-line tool's Model Context Protocol server are reproduced with this package (the generated script checks `plan_hash`, `input_hash` and every value against the run) and the ggplot2 recipes the server generates, rendered on the bundled sample data (opnca#66). ggplot2 is added to Suggests for the article only.

# opnca 0.2.4

* `as.data.frame()` of an `opnca()` result gains the trailing columns `plan_hash` and `input_hash`. The first is the SHA-256 of the calculation specification (metrics and policies; the same for both engines) and the second that of the input batch before any policy is applied, so a result can be tied to the data and the settings that produced it. Neither covers the software version or toolchain. The crates are re-synced to the core with this change (opnca `f4d3cfc`).
* `opnca()` gains `exposure_engine = "blocked"` (default `"fused"`): the fused exposure kernel is run on a blocked layout in which the values of eight profiles at one sample index are adjacent. Results equal those of `"fused"` to rounding and the terminal-slope selection is unchanged; it is rejected with `engine = "reference"` and with the censored and multiple-imputation modes (#19, engine change in opnca#63). The exposure metrics are also no longer computed twice when terminal-slope metrics are requested.
* `opnca()` listed profile ids with a linear scan per input row, so its time grew with the square of the number of profiles (about 17 of 18 s for 50,200 profiles of 11 samples). Ids are now collected in first-seen order in linear time; results are unchanged (#18).

* Repository, site and issue links point at the `mantra-opnca` organization instead of
  the personal `jprybylski` account (`DESCRIPTION`, `_pkgdown.yml`, README, help pages).
* The pkgdown navbar adds a "Get started" link and builds the Articles menu from the
  `articles:` index, so the menu cannot drift from the index. The launch-options article
  is retitled "Launching the app: options, API and security" and the regulatory article
  is retitled "Regulatory research modules".
* Articles, README and help pages were rewritten to the maintainers' documentation
  style; the unqualified speed statement in the README was removed.

## IV bolus without a dose-time sample (core opnca#58, opnca-r#15)

* **Fix:** an `iv-bolus` profile whose first sample is after the dose time (no `t = 0`
  row) used to start integration at that sample and return `status = "ok"` with no flag,
  so `auclast`, `aumclast`, `aucinf_*`, `pct_auc_extrapolated`, `cl`, `vz`, `vss` and
  `mrt_*` were biased (area low, clearance and volumes high; on base R's `Indometh`,
  `AUClast` was 18-31% below NonCompart's). The area from the dose time to the first
  sample is now added by default from a log-linear `C0` back-extrapolated from the first
  two samples, matching PKNCA run on its own `C0`. **Results change for such profiles;
  every other profile and route is unchanged.**
* New argument `iv_bolus_c0 = c("back-extrapolate", "none")` on `opnca()`,
  `opnca_bioequivalence()` and `screen_outliers()`. `"none"` restores the old numbers,
  now flagged.
* `$results$flags` carries the new flags `c0_back_extrapolated` (area added from the
  extrapolated `C0`) and `leading_area_missing` (area not added: `iv_bolus_c0 = "none"`
  or `C0` not estimable). `opnca()` warns, naming the profiles, for
  `leading_area_missing`. `cmax`, `tmax`, `clast` and the terminal fit never use the
  extrapolated `C0`.
* The crates are re-synced to the core with this change.

## `integration = "log-down"` is now a distinct rule (core opnca#57)

* **Fix:** `integration = "log-down"` (in `opnca()`, `opnca_bioequivalence()` and
  `screen_outliers()`) silently returned the `"linear-up-log-down"` numbers. It now
  log-integrates every positive, unequal segment, rising ones included, so its `AUClast`,
  `AUMClast`, `AUCinf`, dose-normalised AUC, renal clearance and the BE/outlier results
  differ from the default exactly through the rising segments. **Results under
  `"log-down"` change; `"linear"` and `"linear-up-log-down"` do not.** PKNCA has no
  pure log-down rule, so there is no PKNCA comparator for it.
* The crates are re-synced to the core with this fix.

## Data format conventions

* **Fix:** the NONMEM convention mapped `infusion_duration` to `RATE`, which is an
  infusion *rate* (amount/time), not a duration. `check_data_format()` and
  `suggest_opnca_args()` now map it to `DUR`, and when a NONMEM-style frame has `RATE`
  but no `DUR` the report says why `RATE` was not used (derive `DUR = AMT / RATE`
  yourself). The data-format conventions article is updated to match (opnca-r#14).

## Bioequivalence and outlier screening follow `opnca()`'s exposure (core opnca#56, opnca-r#13)

* **Fix:** `opnca_bioequivalence()` and `screen_outliers()` integrated `AUClast` with a
  hard-coded linear trapezoid, ignoring `opnca()`'s default linear-up/log-down rule, so
  they analysed a different exposure than `opnca()` reports for the same data. They now
  take per-profile exposure from the same path as `opnca()`. On the shipped
  `be_2x2_sample.csv`, the `auclast` GMR changes from 0.966567 to 0.966104, which is the
  contrast of the per-profile `AUClast` `opnca()` reports. **Results for `auclast` (and
  the AUC-based outlier quantities) change under the default; pass
  `integration = "linear"` to reproduce earlier releases.** `cmax` is unaffected.
* New `integration` argument (`"linear-up-log-down"` default, `"linear"`, `"log-down"`)
  on both functions, shared with `opnca()`. Both also gain `blq_predose`, `blq_postdose`,
  `blq_terminal` and `missingness` (`"exclude-and-bridge"` or `"exclude-no-bridge"`).
  `opnca_bioequivalence()` gains `lloq`, `blq`, `missing` and `excluded` column
  arguments, which it previously could not read.
* Decision sensitivity (`sensitivity = TRUE`) now differentiates the integration rule
  actually used, including log segments and gaps, and `d_ci_width_d_conc` is the exact
  derivative of the ratio-scale CI width. It is defined for 2x2 designs only.
* `opnca_bioequivalence()` supports the `auclast` and `cmax` metrics; `aucinf_obs`
  (formerly silently analysed as `AUClast`) is rejected. `screen_outliers()` rejects
  `aucinf_obs` and `lambda_z` the same way.
* The crates are re-synced to the core with these fixes.

## Documentation

* The README, `DESCRIPTION`, `?opnca` (new "Intended use" section) and the getting-started and bioequivalence articles now state that opnca is a research tool, not validated for clinical, diagnostic or regulatory use, and that verifying results for a given application is the user's responsibility (core opnca#45).

# opnca 0.2.3

## Analysis tensors

* New `opnca_tensors()` returns the aligned `[profile, time]` concentration, actual
  time, optional nominal time / LLOQ and observation-state masks (`structural`,
  `observed`, `blq`, `missing`, `excluded`) an analysis consumes, at the `input` and
  policy-`prepared` stages (or both). The prepared stage adds `usable`, `barrier` and
  `blq_substituted`. It is one batch call into the core's versioned
  `opnca-analysis-tensors/v1` snapshot API, shared with `opnca tensors`; R does not
  reimplement the tensorization or the BLQ / missingness policy. Numeric tensors are
  doubles, masks are logical, structural padding stays in place, and only conventional
  (observed-only) data are exposed. `fields =` limits what is copied.
* `print()` and `as.data.frame()` (a lossless long form) methods, `as_numpy()` for
  NumPy arrays (needs the optional `reticulate`), and `output =` /
  `write_opnca_tensors()` for the core's portable `.npz` + JSON manifest export.
* New "Analysis tensors" article with NumPy, PyTorch and TensorFlow examples; those
  libraries stay optional.
* `opnca()` and `opnca_tensors()` share one helper for the optional per-row columns.

## Interactive app

* FIM and outlier screening now run as background jobs in a worker process, so
  a long run (e.g. a cohort FIM) no longer freezes the rest of the app. A
  banner shows what is running and for how long on every tab, and has a Cancel
  button that stops the run; only one analysis runs at a time. New routes:
  `POST /api/v1/jobs`, `GET /api/v1/jobs/<id>` and `POST /api/v1/jobs/<id>/cancel`
  (the synchronous `/api/v1/analysis/{fim,outliers}` routes are unchanged).
  Progress is elapsed time, not a percentage.
* A status hint (such as the "up to 4 models" message in FIM) no longer follows
  you to another tab; the FIM cap message is also shown beside the chosen models.

## Documentation and validation

* The vendored Rust crates now report the upstream opnca version they were
  synced from (0.1.2, not 0.1.0). `src/rust/UPSTREAM` records it, and a CI
  check, a Rust test and an optional pre-commit hook keep the manifests from
  drifting again (mantra-opnca/opnca-r#10).

* The administration route is a required column and is now documented as such:
  a "Route" section in `?opnca` (linked from the other functions that take a
  `route`), the "Data format conventions" and getting-started articles, the
  README and the app tour list the accepted values (`iv-bolus`, `iv-infusion`,
  `extravascular` and aliases; `"intravascular"` is not accepted).
* `opnca()`, `opnca_morphometry()`, `screen_outliers()`, `opnca_bioequivalence()`,
  `validate_engines()` and `opnca_fim()` check the route before calling the
  engine and say which column or values are wrong and what is accepted, instead
  of an engine "row 0" parse error or a subsetting error. `opnca_fim()` used to
  match the route loosely and silently treat anything it did not recognise
  (including a missing or blank route) as extravascular; it is now as strict as
  `opnca()` and hands the engine the canonical spelling.
* `check_data_format()` marks `route` as required for every convention.
* In the app the Route mapping is marked required (no "(none)" choice), and an
  unmapped, blank or unrecognised route is a data-check error that blocks the
  analysis.

## App

* The FIM, Morphometry and Outliers concentration-time charts have a log-scale
  toggle, like the Profiles and Results views.
* Loading a different dataset now clears the Results and Export views instead of
  re-labelling the previous run as if it belonged to the new data. Each load has
  an id, so even re-loading the same file starts fresh, and a run records the
  dataset it came from (shown in the Export record and script).
* New demo datasets: a synthetic ascending-dose study (five dose cohorts) and a
  synthetic twice-daily multiple-dose regimen with Day 1 and steady-state
  profiles. The Analyze view has a dosing-interval (tau) box, pre-filled for the
  multiple-dose demo, that enables the steady-state parameters.
* Generated code now reads bundled examples with
  `system.file("extdata", <file>, package = "opnca")` and names the data after
  the example (for instance `theoph_sample`); your own data is called `df`
  (never `data`, which is also a base R function). Snippets that use the app's
  exclusion column now include the code that recreates it, and tests run the
  generated code in R and compare it with the app's results.
* Box plots: panel titles are two lines with room for many parameters, and there
  is a log-scale toggle.
* The terminal-line toggle is only offered when a single profile is shown.
* FIM profile buttons marked `!` now explain why on hover, and there is a
  legend; `RankDeficient` gets its own colour.

## Engine

* `opnca()` gains `tau`, the dosing interval (a number, or a column name), which
  enables AUCtau, Cavg,ss, fluctuation, swing and peak/trough ratio. The
  underlying `RawColumns` gains an optional `interval` column that becomes the
  batch's `interval_bounds`.
* Vendored Rust crates re-synced to upstream opnca 0.1.3 (`src/rust/UPSTREAM`,
  version-checked against it).

# opnca 0.2.2

## Documentation

* Only three articles are built as package vignettes (getting started,
  bioequivalence and outliers, interactive app); the rest are pkgdown articles,
  grouped in the site's Articles menu, with the app tour listed first
  (mantra-opnca/opnca-r#7). Help pages now link to those articles by URL.

## Engine

* Re-synced the core Rust crates to opnca 0.1.2. An interior observation
  flagged through `excluded` is now bridged like a `missing` one (and like a
  deleted row) under the default `missingness = "exclude-and-bridge"`, so
  AUClast, AUCinf and AUMC no longer lose the area of the adjacent interval;
  `"exclude-no-bridge"` still blocks integration. Previously such an exclusion
  could roughly halve AUClast (mantra-opnca/opnca#48). The help for the
  `missing`/`excluded` arguments now says how they are treated.

## Interactive app

* Export lists the Morphometry and FIM tables as CSV downloads once those tools have run.
* FIM draws excluded observations as grey crosses, and explains when every observation of the
  chosen subject is excluded.
* A help drawer (the **?** button or the `?` key) explains the current view.

* FIM's profile mode has a Compare models tab: a sentence on whether the best structure is
  well identified, bars and a fit-versus-identifiability scatter coloured by identifiability,
  a sortable table with every criterion, criterion and convergence / identifiability filters,
  grouping of equivalent fits, and up to four models marked across the charts. Fitted subjects
  get a warning badge in the subject strip when their top structure is not well identified.
  Marked models are drawn as dotted curves on the subject's plot (the best ten come back with
  the fit via `top_k`, others are fitted when marked) and their parameter estimates are shown
  side by side. The generated R code now restricts the data to the chosen subject, and runs
  `opnca_fim(top_k = )` in profile mode. Cohort runs summarise subject winners by structure.
* Outliers gains a per-profile review: a strip of profiles with flagged-point
  badges, a plot where clicking a point ticks or unticks it, and a table of the
  profile's points with the rules that flagged them. Flagged points are
  proposed, you tick or untick, and "Apply changes" sends only the difference
  (excluding with the rule or "manual" as the source, and restoring).
  Morphometry and FIM show whether observations are excluded before you run,
  Morphometry draws excluded observations as crosses and badges the subjects
  that have any, and a result made before an exclusion changed is marked out
  of date instead of disappearing.
* Fixed a startup race in which clicking a demo dataset before the first load
  finished could show the previous dataset in the page while the server held
  the new one.
* Outliers, Morphometry and FIM share a quiet layout: a run bar with the one
  choice that matters, the Run button and a line saying whether observations
  are excluded; settings and the generated R call are optional folds; results
  come as summary cards, themed charts and tabs (long tables are capped).
  Morphometry's tables follow the selected subject; FIM offers cohort / profile
  / initial estimates as a plain choice and shows NONMEM, Monolix, Pumas and
  nlmixr2 blocks as highlighted, copyable tabs. A dataset change returns each
  tool to its empty state.
* New Export view: parameter tables as wide, long or summary-statistics CSV,
  a publication-size figure (profiles or a parameter boxplot, PNG or SVG,
  always dark-on-white), and an analysis record - a JSON description of the
  run (settings, terminal-phase rules, exclusions with their sources, package
  version, a fingerprint of the data) plus an R script that repeats it. New
  `GET /api/v1/dataset/fingerprint` route.
* `opnca_app()` has a redesigned shell: a left-rail workflow navigation, a
  Data view with demo cards, drag-and-drop CSV upload, a dataset summary with
  format checks, a shared column mapping (remembered in the browser and applied
  to every view) and a preview table, light/dark/auto theming, and toast
  notifications. Plotly and the UI font are now bundled, so the app no longer
  needs internet access. New `GET /api/v1/dataset/preview` route.
* The Profiles view now shows each subject's terminal phase: the points in the
  regression, the fitted line, half-life, lambda_z, adjusted R^2, window and
  span, a thumbnail strip with per-profile status, and the candidate windows
  with the rules that rejected them. Changing a terminal-phase rule re-runs
  the engine for every profile, and the rules stay in step with the Analyze
  view. New `POST /api/v1/analysis/terminal` route.
* The Data view runs graded data checks (numeric times and concentrations,
  negative or missing values, repeated times, profiles too short for a
  half-life, inconsistent doses) and blocks the analysis on errors. New
  `GET /api/v1/dataset/qc` route.
* The Analyze view has metric presets, a sticky code-and-run panel, and a
  "Run analysis" button that opens the new Results view: a per-profile parameter
  table with units, summary statistics (mean, SD, CV%, geometric mean and CV%,
  median, range) optionally split by dose, profile overlay / mean +/- SD / grid
  plots, and boxplots.
* The terminal phase is shown only when it is an estimand: with no
  half-life-dependent parameter selected, or data too sparse to fit one, the
  Profiles view hides the regression, rules and half-life badges, the Analyze
  view folds its terminal-phase rules away and leaves them out of the code, and
  the "too few points" warning is dropped.
* Observations can be excluded by hand on the Profiles view (click a point, use
  the Points table, or exclude a whole profile). Excluded points are drawn as
  crosses, left out of connecting lines, fits, means and the analysis, listed in
  an Exclusions panel with their source ("manual" or the Outliers tier) and can
  be restored. Changing exclusions marks existing Results as out of date. New
  `GET /api/v1/dataset/exclusions` route; `POST /api/v1/dataset/exclude` gains
  `value` (restore) and `source`.
* Code panels throughout the app are syntax-highlighted with a Copy button, and
  the Profiles and Results views show R code for what is on screen (including
  the exclusions).
* The column mapping now remembers an explicit "(none)" for optional columns,
  charts re-measure themselves after a window resize, and long subject
  identifiers no longer widen the page.

# opnca 0.2.1

## Bug fixes

* `opnca()` gained an `aumc_linear_rule` parameter. Linear-segment AUMC now
  defaults to the trapezoid applied to the sampled `(t, t*C)` points, matching
  PKNCA and Phoenix WinNonlin; the previous exact-integral formula is still
  available as `aumc_linear_rule = "exact-piecewise-linear"`. This changes
  `aumclast`, `aumcinf_obs`/`aumcinf_pred`, `mrt_inf`, `mrt_system`, and `vss`
  on any profile with a non-constant linearly-integrated segment (every rising
  segment under the default `linear-up-log-down` integration method).
  `aumclast`/`aumcinf`/`mrt_inf`/`vss` are now checked against PKNCA for the
  first time.

# opnca 0.2.0

## New features

* `opnca_app()`: closes #5.
  * A shared profile selector (dropdown plus Prev/Next stepper) lets the
    Profiles chart/table, the Code Generator's preview table, and the
    Morphometry chart isolate one profile's/subject's data instead of only
    an all-profiles overlay.
  * The FIM tab now plots results: a candidate-structure coverage/mean
    delta-GIC chart in `cohort` mode, and a fitted-curve-vs-observed
    overlay in `profile` mode (which now also gets its own profile
    selector - `opnca_fim(mode = "profile")` has no "which profile"
    argument of its own, so the app narrows the dataset to the chosen
    subject before calling it).
  * `opnca_fim(mode = "profile")` gained `observed`/`fitted_curve` data
    frames (that profile's own observed points, and a dense curve from the
    winning fit's own model) - what the app's new profile-mode plot reads,
    also usable directly from R.
  * New Outliers tab, running `screen_outliers()`: a concentration-time
    chart with observation-level triggers marked, plus the observation/
    trajectory/metric/sensitivity tables the function returns.
  * The Code Generator's preview table (and every other results table in
    the app) is now a shared, styled component: alternating row shading,
    right-aligned/formatted numeric columns, and click-to-sort columns.
    Cell values are HTML-escaped everywhere now, closing a latent
    unescaped-`innerHTML` gap in three of the four tables that predated
    this shared renderer.
  * A new bundled demo dataset, `theoph_full.csv` (all 12 subjects from
    R's built-in `datasets::Theoph`), alongside the existing single-subject
    `theoph_sample.csv` and the synthetic `cohort_sample.csv`.
  * A fuller visual redesign: card-style panels, a refined spacing/type
    scale, pill-style tabs, better table/button states, and
    `prefers-color-scheme: dark` support.
  * Follow-up polish: the Code Generator tab is renamed "NCA" and its
    Metrics checklist is now grouped into labeled sub-sections (exposure,
    terminal phase, clearance/volume, steady-state, dose-normalized)
    instead of one long unorganized grid.
  * `screen_outliers()` gained `run_observation`/`run_trajectory`/
    `run_metric`, letting each of Tiers 1-3 be skipped independently (a
    real skip, not just a display filter - useful for a cohort too small
    for Tier 2's 3-profile minimum). The Outliers tab exposes all three,
    plus every `point_outlier_rules()` threshold (shared by Tiers 1 and 3)
    and the trajectory quantile (Tier 2), each pre-filled with its real
    default rather than left blank.
  * The FIM and Morphometry tabs now expose every tunable parameter their
    underlying function accepts (previously a small, not-very-representative
    subset), organized into labeled fieldsets, each pre-filled with its
    real default.
  * The NCA, Morphometry, FIM, and Outliers tabs each show a copyable,
    live-updating generated-code panel for the function they run
    (`opnca()`, `opnca_morphometry()`, `opnca_fim()`, `screen_outliers()`
    respectively) - previously only the NCA tab had this.
  * The Outliers tab can now "apply" a screening result: buttons mark
    flagged Tier 1 points or Tier 2/3 flagged profiles as excluded in a
    shared `OPNCA_EXCLUDED` column on the loaded dataset, which the NCA,
    Morphometry, and FIM tabs' own "Excluded" column picker automatically
    selects - closing the loop from "found an outlier" to "excluded it"
    without leaving the app. `opnca_fim()` has no native excluded-
    observation concept, so the FIM route filters excluded rows out of the
    data itself before calling it.
  * The FIM tab's profile selector now cycles like Morphometry's: after the
    first run, changing the selected profile (dropdown or Prev/Next)
    automatically re-runs the analysis for the newly chosen profile, rather
    than requiring "Run FIM analysis" to be clicked again each time. Unlike
    Morphometry (one call covers every subject), `opnca_fim(mode =
    "profile")` fits exactly one profile per call, so this is a real
    re-run, not a client-side filter.
  * The FIM tab's "Cohort parameters" table now states which recommended
    structure its typical values/IIV recommendations belong to.
  * Every generated-code results section is now a collapsed-by-default
    `<details>` element, so a FIM cohort-mode run (which can produce up to
    seven sections at once) stays scannable.
  * Fixed a real bug in the generated-code panels (NCA, Morphometry, FIM,
    Outliers): every omitted-if-default argument line ended in a trailing
    comma, including the last one before the closing `)`. R's parser
    accepts a trailing comma before `)` (unlike a syntax error in most
    C-like languages) but parses it as a genuine extra empty argument -
    verified directly against a real R session - so copy-pasting the
    generated code into a function with no `...` (true of every function
    these panels generate code for) failed with "unused argument
    (alist())". Argument lines are now joined with `,\n` instead of each
    carrying its own trailing comma.

## New features

* Add `check_data_format()`/`suggest_opnca_args()` to detect whether input
  data follows ADaM PC/EX, NONMEM-style, or opnca-native column conventions
  and report matches, gaps, and unit labels found (no automatic
  transformation or unit conversion). Closes #2.
* Add `opnca_app()`, a local `plumber2` + vanilla-JS/HTML app for browsing
  loaded-dataset concentration-time profiles, generating `opnca()` call
  code (including the full terminal-phase/`lambda_z` selection rule set,
  not just Tmax exclusion) with a live results preview, and visualizing
  cohort morphometry and FIM compartmental-analysis results. Closes #3.

## Documentation

* Add a data-format-conventions vignette
  (`vignette("a08-data-format-conventions")`).
* Add an interactive-app vignette (`vignette("a09-interactive-app")`).

# opnca 0.1.0

## New features

* Batch-level R bindings (via extendr) to the opnca Rust tensor-native
  pharmacokinetic NCA engine: `opnca()`, `diagnostics()`,
  `terminal_candidates()`, `terminal_rules()`.
* Bioequivalence and outlier/missingness tooling: `opnca_bioequivalence()`,
  `screen_outliers()`, `point_outlier_rules()`, `blq_model()`,
  `imputation_model()`.
* Cohort morphometry: `opnca_morphometry()`.
* Optimal sampling design: `opnca_sampling_design()`.
* Regulatory research modules: `opnca_cqt()`, `opnca_dose_proportionality()`,
  `opnca_metabolite()`, `opnca_fim()`.
* Validation and benchmarking against the reference engine:
  `validate_engines()`, `benchmark_opnca()`.

## Documentation

* Add a pkgdown site, a categorized roxygen2 reference index, and per-module
  vignettes covering core NCA, bioequivalence/outliers/BLQ, cohort
  morphometry, optimal sampling design, the regulatory research modules, and
  validation/benchmarking. Closes #1.
* Fix the README's R-package documentation link, which only resolved inside
  a parent-monorepo checkout and 404'd for a standalone clone of this repo.

## Infrastructure

* Add CI (`R-CMD-check`, `test-coverage`), a `pkgdown` build/deploy workflow,
  and `VERSION`-file-driven release automation.
* Align `DESCRIPTION`, `.Rbuildignore`, and `.gitignore` with this package's
  sibling R packages (author metadata, `URL`/`BugReports`,
  `Config/testthat/edition`, standard R-project ignores) and add a `LICENSE`
  file (Apache License 2.0, matching the existing `DESCRIPTION` field).
