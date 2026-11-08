// Regenerates the screenshots used by the pkgdown "app tour" article
// (vignettes/articles/img/). Run against a real app so the figures show real
// results, not fixtures:
//
//   cd tests/e2e && npm ci && node screenshots.js
//
// or point it at an already-running app with OPNCA_APP_URL=http://127.0.0.1:PORT
// (e.g. `opnca_app()` from an R session). Output is deterministic apart from
// the package version shown in the rail.
const path = require("path");
const fs = require("fs");
const { startApp, stopApp } = require("./helpers/opnca-app");
const { EDGE_FILES, multiDose } = require("./helpers/fixtures");

function loadChromium() {
  try {
    return require("@playwright/test").chromium;
  } catch (e) {
    return require("playwright-core").chromium;
  }
}

const OUT = path.join(__dirname, "..", "..", "vignettes", "articles", "img");

// One entry per figure: a name, the colour scheme / viewport, and an async
// `prepare(page)` that drives the app into the state to capture.
const SHOTS = [
  { name: "data-view-light", scheme: "light", width: 1280, height: 900, prepare: prepareData },
  { name: "data-view-dark", scheme: "dark", width: 1280, height: 900, prepare: prepareData },
  { name: "data-view-phone", scheme: "light", width: 390, height: 800, prepare: prepareData },
  { name: "profile-viewer", scheme: "light", width: 1280, height: 900, prepare: prepareViewer },
  { name: "profile-viewer-log", scheme: "light", width: 1280, height: 900, prepare: prepareViewerLog },
  { name: "profile-viewer-rules", scheme: "light", width: 1280, height: 900, prepare: prepareViewerRules },
  { name: "profile-viewer-dark", scheme: "dark", width: 1280, height: 900, prepare: prepareViewer },
  { name: "data-checks-error", scheme: "light", width: 1280, height: 900, prepare: prepareBadData },
  { name: "analyze-view", scheme: "light", width: 1280, height: 900, prepare: prepareAnalyze },
  { name: "results-parameters", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareResults(p, "params") },
  { name: "results-summary", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareResults(p, "summary") },
  { name: "results-profiles-grid", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareResults(p, "grid") },
  { name: "results-boxplots", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareResults(p, "boxplots") },
  { name: "profile-exclusions", scheme: "light", width: 1280, height: 900, prepare: prepareExclusions },
  { name: "profile-no-terminal", scheme: "light", width: 1280, height: 900, prepare: prepareNoTerminal },
  { name: "profile-sparse", scheme: "light", width: 1280, height: 900, prepare: prepareSparse },
  { name: "results-missing", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareMultiDose(p, "params") },
  { name: "results-grouped-summary", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareMultiDose(p, "summary") },
  { name: "results-grouped-profiles", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareMultiDose(p, "mean") },
  { name: "export-view", scheme: "light", width: 1280, height: 1000, prepare: prepareExport },
  { name: "morphometry-setup", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareAdvanced(p, "morphometry", "setup") },
  { name: "morphometry-result", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareAdvanced(p, "morphometry", "run") },
  { name: "morphometry-one-subject", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareAdvanced(p, "morphometry", "subject") },
  { name: "fim-setup", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareAdvanced(p, "fim", "setup") },
  { name: "fim-cohort", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareAdvanced(p, "fim", "run") },
  { name: "fim-initial-estimates", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareAdvanced(p, "fim", "estimates") },
  { name: "outliers-setup", scheme: "light", width: 1280, height: 1100, prepare: (p) => prepareAdvanced(p, "outliers", "setup") },
  { name: "outliers-result", scheme: "light", width: 1280, height: 1200, prepare: (p) => prepareAdvanced(p, "outliers", "run") },
  { name: "outliers-grouped", scheme: "light", width: 1280, height: 1100, prepare: prepareOutliersGrouped },
  { name: "outliers-review", scheme: "light", width: 1280, height: 1200, prepare: (p) => prepareAdvanced(p, "outliers", "review") },
  { name: "outliers-applied", scheme: "light", width: 1280, height: 1200, prepare: (p) => prepareAdvanced(p, "outliers", "applied") },
  { name: "data-view-grouping", scheme: "light", width: 1280, height: 1100, prepare: (p) => prepareGrouped(p, "data") },
  { name: "results-group-by-columns", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareGrouped(p, "summary") },
  { name: "dose-proportionality-setup", scheme: "light", width: 1280, height: 900, prepare: (p) => prepareDoseProportionality(p, "setup") },
  { name: "dose-proportionality-result", scheme: "light", width: 1280, height: 1900, prepare: (p) => prepareDoseProportionality(p, "run") },
  { name: "bioequivalence-setup", scheme: "light", width: 1280, height: 1100, prepare: (p) => prepareBioequivalence(p, "setup") },
  { name: "bioequivalence-result", scheme: "light", width: 1280, height: 2000, prepare: (p) => prepareBioequivalence(p, "run") },
  { name: "bioequivalence-custom-design", scheme: "light", width: 1280, height: 1100, prepare: (p) => prepareBioequivalence(p, "custom") },
  { name: "fim-idle", scheme: "light", width: 1280, height: 640, prepare: (p) => prepareAdvanced(p, "fim", "idle") },
  { name: "fim-profile-compare", scheme: "light", width: 1280, height: 1500, prepare: (p) => prepareFimProfile(p, "compare") },
  { name: "morphometry-excluded", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareAdvanced(p, "morphometry", "excluded") },
  { name: "fim-profile-excluded", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareExcludedAdvanced(p, "fim") },
  { name: "export-advanced", scheme: "light", width: 1280, height: 1000, prepare: (p) => prepareExcludedAdvanced(p, "export") },
  { name: "help-drawer", scheme: "light", width: 1280, height: 900, prepare: prepareHelp },
  { name: "results-code", scheme: "light", width: 1280, height: 900, prepare: prepareResultsCode }
];

async function prepareData(page) {
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await page.waitForFunction(() =>
    document.getElementById("dataset-label").textContent.includes("cohort_sample.csv"));
  // Subject count arrives from a follow-up request.
  await page.waitForFunction(() =>
    /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
}

// The viewer opens on the first profile; wait until the engine's answer and
// the plot have both landed before capturing.
async function openViewer(page) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="profiles"]').click();
  await page.waitForSelector("#pv-summary .stat");
  await page.waitForSelector("#pv-chart .main-svg");
  await page.waitForTimeout(500);
}

async function prepareViewer(page) {
  await openViewer(page);
}

async function prepareViewerLog(page) {
  await openViewer(page);
  await page.locator("#pv-log").click();
  await page.waitForTimeout(300);
}

// Tighten "minimum points" and let the view re-run: the selected window,
// half-life and the per-profile badges all change.
async function prepareViewerRules(page) {
  await openViewer(page);
  await page.locator("#pv-log").click();
  await page.locator('#pv-rules [data-rule="min_points"]').fill("6");
  await page.waitForFunction(() => /Points\s*6/.test(document.getElementById("pv-summary").textContent));
  await page.locator('#pv-rules [data-rule="min_points"]').blur();
  await page.waitForTimeout(500);
}

// A file with clock-time "times": the checks flag it as an error and the
// Analyze view refuses to run.
async function prepareBadData(page) {
  const bad = EDGE_FILES.find((f) => f.name === "clock-times.csv");
  await page.locator("#upload-input").setInputFiles({ name: "clock-times.csv", mimeType: "text/csv", buffer: Buffer.from(bad.csv, "utf8") });
  await page.waitForSelector("#qc-card.qc-error");
  await page.waitForTimeout(300);
}

async function prepareAnalyze(page) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="standard"]').click();
  await page.waitForTimeout(200);
}

// Three dose levels; two top-dose subjects were sampled too early for a
// terminal phase, so their half-life cells are dashes.
async function loadMultiDose(page) {
  await page.locator("#upload-input").setInputFiles({ name: "multi-dose.csv", mimeType: "text/csv", buffer: Buffer.from(multiDose(), "utf8") });
  await page.waitForFunction(() => document.getElementById("dataset-label").textContent.includes("88 rows"));
  await page.waitForFunction(() => /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await page.waitForSelector("#rs-params tbody tr");
}

// The grouped example (twelve profiles with COHORT, ARM and DOSE columns),
// uploaded as a user's own file, with COHORT and ARM as additional grouping
// columns and one defined combination (COHORT x ARM) as the default view on the
// Data view; "summary" goes on to the grouped Summary tab.
async function prepareGrouped(page, pane) {
  await page.locator("#upload-input").setInputFiles(path.join(__dirname, "..", "..", "inst", "extdata", "grouped_sample.csv"));
  await page.waitForFunction(() => document.getElementById("dataset-label").textContent.includes("uploaded file"));
  await page.waitForFunction(() => /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
  for (const col of ["COHORT", "ARM"]) {
    await page.locator("#group-extra-search").fill(col);
    await page.locator('#group-extra-list li[data-col="' + col + '"]').click();
  }
  for (const col of ["COHORT", "ARM"]) {
    await page.locator("#group-combo-pick").selectOption(col);
    await page.locator("#group-combo-add-column").click();
  }
  await page.locator("#group-combo-label").fill("COHORT x ARM");
  await page.locator("#group-combo-add").click();
  await page.locator("#group-default").selectOption({ label: "COHORT x ARM" });
  await page.waitForFunction(() => /default: COHORT x ARM/.test(document.getElementById("group-preview").textContent));
  await page.locator("#group-extra-search").blur();
  await page.waitForTimeout(600);
  if (pane === "data") { return; }
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await page.waitForSelector("#rs-params tbody tr");
  await page.locator("#rs-tab-summary").click();
  await page.waitForSelector("#rs-summary tbody tr");
  await page.waitForTimeout(500);
}

// The dose-proportionality demo is a metric table, so it opens its own view.
async function prepareDoseProportionality(page, state) {
  await page.locator('[data-demo="dose_proportionality_sample.csv"]').click();
  await page.waitForSelector("#panel-dose-proportionality:not([hidden])");
  await page.waitForTimeout(500);
  if (state === "setup") {
    await page.locator("#panel-dose-proportionality details.tool-settings").first().evaluate((d) => { d.open = true; });
    await page.locator("#panel-dose-proportionality details.an-group").evaluateAll((all) => all.forEach((d) => { d.open = true; }));
    await page.waitForTimeout(300);
    return;
  }
  await page.locator("#dp-run").click();
  await page.waitForSelector("#dp-result:not([hidden]) #dp-chart-elasticity .main-svg", { timeout: 60000 });
  await page.waitForTimeout(800);
}

// The bioequivalence demo is a two-period crossover, so it opens its own view.
async function prepareBioequivalence(page, state) {
  await page.locator('[data-demo="be_2x2_sample.csv"]').click();
  await page.waitForSelector("#panel-bioequivalence:not([hidden])");
  await page.waitForFunction(() => document.getElementById("be-layout").textContent.includes("6 subjects"));
  await page.waitForTimeout(500);
  const openAll = () => page.locator("#panel-bioequivalence details").evaluateAll((all) => all.forEach((d) => { d.open = true; }));
  if (state === "setup") {
    await openAll();
    await page.waitForTimeout(300);
    return;
  }
  if (state === "custom") {
    await page.locator('#be-form select[name="design"]').selectOption("custom");
    await openAll();
    await page.waitForSelector("#be-sequences .be-seq-row");
    await page.waitForTimeout(300);
    return;
  }
  await page.locator('#be-form details.tool-settings').nth(2).evaluate((d) => { d.open = true; });
  await page.locator('#be-form details.an-group').nth(1).evaluate((d) => { d.open = true; });
  await page.locator('#be-form input[name="joint"]').check();
  await page.locator('#be-form input[name="bootstrap"]').check();
  await page.locator("#be-run").click();
  await page.waitForSelector("#be-result:not([hidden]) #be-chart-forest .main-svg", { timeout: 60000 });
  await page.waitForTimeout(800);
}

async function prepareMultiDose(page, pane) {
  await loadMultiDose(page);
  if (pane !== "params") {
    await page.locator("#rs-group").selectOption("dose");
  }
  if (pane === "summary") {
    await page.locator("#rs-tab-summary").click();
    await page.waitForSelector("#rs-summary tbody tr");
  } else if (pane === "mean") {
    await page.locator("#rs-tab-profiles").click();
    await page.locator('[data-plot="mean"]').click();
    // The mean is computed in R on a time basis the analyst chooses (opnca-r#50).
    await page.locator("#rs-mean-time-basis").selectOption("actual");
    await page.waitForSelector("#rs-profile-chart .main-svg");
    await page.waitForTimeout(600);
  } else {
    await page.locator("#rs-params th", { hasText: "t½" }).click();
    await page.locator("#rs-params th", { hasText: "t½" }).click();
  }
}

// The advanced tools, in three states: settings (groups opened), a finished
// run, and a run with follow-up interaction.
async function prepareAdvanced(page, tool, state) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="' + tool + '"]').click();
  await page.waitForTimeout(500);
  const panel = "#panel-" + tool;
  if (state === "idle") { return; }
  if (state === "setup") {
    await page.locator(panel + " details.tool-settings").first().evaluate((d) => { d.open = true; });
    await page.locator(panel + " details.an-group").first().evaluate((d) => { d.open = true; });
    await page.waitForTimeout(300);
    return;
  }
  if (state === "excluded") {
    // Exclude cohort-03's peak, as a hand-picked exclusion, then reconstruct.
    await page.evaluate(async () => {
      await fetch(window.opncaApi.url("/api/v1/dataset/exclude"), { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: "USUBJID", time: "ACTUAL_TIME", point_ids: ["cohort-03"], point_times: [4], source: "manual" }) });
      await window.opncaRefreshSchema();
    });
    await page.waitForTimeout(800);
  }
  await page.locator(panel + " button[type=submit]").click();
  await page.waitForSelector(panel + " [id$='-result']:not([hidden]) .js-plotly-plot, " + panel + " [id$='-result']:not([hidden]) .tab-strip", { timeout: 90000 });
  await page.waitForFunction((sel) => !document.querySelector(sel + " button.busy"), panel, { timeout: 90000 });
  await page.waitForTimeout(800);
  if (tool === "morphometry" && (state === "subject" || state === "excluded")) {
    await page.locator("#morphometry-profile-selector .subject-chip", { hasText: state === "excluded" ? "cohort-03" : "cohort-03" }).click();
    await page.waitForTimeout(800);
  }
  if (tool === "outliers" && (state === "review" || state === "applied")) {
    await page.locator("#outliers-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
    await page.waitForTimeout(800);
    // Keep the big peak on purpose.
    await page.locator("#ol-points tbody tr", { hasText: "265.056" }).locator("input").uncheck();
    await page.waitForTimeout(400);
  }
  if (tool === "fim" && state === "estimates") {
    await page.locator("#fim-tables [role=tab]", { hasText: "Initial estimates" }).click();
    await page.waitForTimeout(500);
  }
  if (tool === "outliers" && state === "applied") {
    await page.locator("#ol-apply-selection").click();
    await page.waitForFunction(() => /excluded/.test(document.getElementById("outliers-exclusions").textContent) && !/No observations/.test(document.getElementById("outliers-exclusions").textContent));
    await page.waitForTimeout(800);
  }
}

// Outliers on the ascending-dose study, compared within each dose level.
async function prepareOutliersGrouped(page) {
  await page.locator("#upload-input").setInputFiles(path.join(__dirname, "..", "..", "inst", "extdata", "ascending_dose_sample.csv"));
  await page.waitForFunction(() => document.getElementById("dataset-label").textContent.includes("uploaded file"));
  await page.waitForFunction(() => /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
  await page.locator('.tab-button[data-tab="outliers"]').click();
  await page.waitForTimeout(500);
  await page.locator("#ol-compare-within").selectOption({ label: "Dose" });
  // The log scale, as the guide advises for dose-ranging data: the sharp-bend check has a
  // raw-scale threshold, so on the original scale it flags the high doses wholesale.
  await page.locator("#panel-outliers details.tool-settings").first().evaluate((d) => { d.open = true; });
  await page.locator("#panel-outliers details.an-group", { hasText: "Observation and parameter checks" }).first().evaluate((d) => { d.open = true; });
  await page.locator('#outliers-form select[name="scale"]').selectOption("log");
  await page.locator("#panel-outliers details.tool-settings").first().evaluate((d) => { d.open = false; });
  await page.locator("#panel-outliers button[type=submit]").click();
  await page.waitForSelector("#panel-outliers #outliers-result:not([hidden]) .js-plotly-plot", { timeout: 90000 });
  await page.waitForFunction(() => !document.querySelector("#panel-outliers button.busy"), null, { timeout: 90000 });
  // Show the context line, the cards and the Groups table; the per-profile review of five dose
  // groups is hundreds of rows and has its own figure (outliers-review).
  await page.locator("#outliers-tables [role=tab]", { hasText: "Groups" }).click();
  await page.locator("#ol-review").evaluate((el) => { el.hidden = true; el.style.display = "none"; });
  await page.waitForTimeout(800);
}

// FIM in profile mode: fit a few subjects so the strip carries its warning badges,
// then open the model comparison for the most interesting one.
async function prepareFimProfile(page, state) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="fim"]').click();
  await page.locator("#fim-mode-select").selectOption("profile");
  // Fit a few subjects first so the strip carries its warning badges in the picture.
  const subjects = ["cohort-01", "cohort-02", "cohort-03"];
  for (const name of subjects) {
    await page.locator("#fim-profile-selector .subject-chip", { hasText: name }).click();
    if (name === subjects[0]) { await page.locator("#fim-run").click(); }
    await page.waitForSelector("#fim-result:not([hidden]) .fim-insight, #fim-result:not([hidden]) .tab-strip", { timeout: 90000 });
    await page.waitForFunction(() => !document.querySelector("#panel-fim button.busy"), null, { timeout: 90000 });
    await page.waitForTimeout(600);
  }
  if (state === "compare") {
    await page.waitForSelector("#fim-tables .fim-insight");
    // Mark the overparameterized winner and the best well-identified alternative.
    const boxes = page.locator(".fim-compare-table tbody input[type=checkbox]");
    await boxes.nth(0).check();
    await page.locator(".fim-compare-table tbody tr", { hasText: "Well identified" }).first().locator("input").check();
    await boxes.nth(1).check();   // a weakly identified two-compartment model
    await page.waitForFunction(() => document.querySelectorAll("#fim-chart .legendtext").length >= 4, null, { timeout: 30000 });
    await page.waitForTimeout(800);
  }
}

// Exclude cohort-03's peak, run Morphometry and a FIM profile fit on it, then
// show either the FIM plot (crosses) or the Export view (advanced tables).
async function prepareExcludedAdvanced(page, view) {
  await prepareData(page);
  await page.evaluate(async () => {
    await fetch(window.opncaApi.url("/api/v1/dataset/exclude"), { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "USUBJID", time: "ACTUAL_TIME", point_ids: ["cohort-03"], point_times: [4], source: "manual" }) });
    await window.opncaRefreshSchema();
  });
  await page.waitForTimeout(800);
  if (view === "export") {
    await page.locator('.tab-button[data-tab="morphometry"]').click();
    await page.locator("#panel-morphometry button[type=submit]").click();
    await page.waitForSelector("#morphometry-result:not([hidden]) .js-plotly-plot", { timeout: 90000 });
    await page.waitForFunction(() => !document.querySelector("#panel-morphometry button.busy"), null, { timeout: 90000 });
  }
  await page.locator('.tab-button[data-tab="fim"]').click();
  await page.locator("#fim-mode-select").selectOption("profile");
  await page.locator("#fim-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.locator("#fim-run").click();
  await page.waitForSelector("#fim-result:not([hidden]) .fim-insight", { timeout: 90000 });
  await page.waitForFunction(() => !document.querySelector("#panel-fim button.busy"), null, { timeout: 90000 });
  await page.waitForTimeout(800);
  if (view === "export") {
    await page.locator('.tab-button[data-tab="export"]').click();
    await page.waitForSelector("#ex-adv-list li");
    await page.waitForTimeout(400);
  }
}

async function prepareHelp(page) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="fim"]').click();
  await page.locator("#help-button").click();
  await page.waitForSelector("#help-dialog[open]");
  await page.waitForTimeout(300);
}

async function prepareExport(page) {
  await openViewer(page);
  // One hand-excluded point so the record has an exclusion to report.
  await page.locator("details:has(> summary:text-is('Points'))").evaluate((d) => { d.open = true; });
  await page.locator("#pv-points tbody tr").last().getByRole("button", { name: /^Exclude/ }).click();
  await page.waitForSelector("#pv-exclusions > summary:text-is('Exclusions (1)')");
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await page.waitForSelector("#rs-params tbody tr");
  await page.locator('.tab-button[data-tab="export"]').click();
  await page.waitForSelector("#ex-facts dd");
  await page.waitForSelector("#ex-code .code");
}

async function prepareResults(page, pane) {
  await prepareAnalyze(page);
  await page.locator("#codegen-preview").click();
  await page.waitForSelector("#rs-params tbody tr");
  if (pane === "summary") {
    await page.locator("#rs-tab-summary").click();
    await page.waitForSelector("#rs-summary tbody tr");
  } else if (pane === "grid") {
    await page.locator("#rs-tab-profiles").click();
    await page.locator('[data-plot="grid"]').click();
    await page.waitForSelector("#rs-profile-chart .main-svg");
    await page.waitForTimeout(600);
  } else if (pane === "boxplots") {
    await page.locator("#rs-tab-boxplots").click();
    await page.waitForSelector("#rs-box-chart .main-svg");
    await page.waitForTimeout(600);
  }
}

// A hand-excluded observation: struck out on the plot, dropped from the line
// and the regression, listed with its source and the R code to reproduce it.
async function prepareExclusions(page) {
  await openViewer(page);
  await page.locator("summary", { hasText: /^Points$/ }).evaluate((s) => { s.parentElement.open = true; });
  await page.locator("#pv-points tbody tr").nth(3).getByRole("button", { name: /^Exclude/ }).click();
  await page.waitForFunction(() => /Exclusions \(1\)/.test(document.getElementById("pv-exclusions-summary").textContent));
  await page.waitForSelector("#pv-summary .stat");
  await page.locator("#pv-exclusions").evaluate((d) => { d.open = true; });
  await page.waitForTimeout(800);
}

// Only exposure parameters selected: no terminal phase is an estimand, so the
// regression, its rules and the half-life badges are absent.
async function prepareNoTerminal(page) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="none"]').click();
  for (const m of ["cmax", "tmax", "auclast"]) {
    await page.locator('#codegen-form input[name="metric_' + m + '"]').check();
  }
  await page.locator('.tab-button[data-tab="profiles"]').click();
  await page.waitForSelector(".pv-thumb[data-id]");
  await page.waitForSelector("#pv-chart .main-svg");
  await page.waitForTimeout(500);
}

// Sparse sampling (two samples per subject) with a half-life requested.
async function prepareSparse(page) {
  const rows = ["USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE"];
  for (let s = 1; s <= 6; s++) {
    rows.push("P" + s + ",1," + (10 + s) + ",100,extravascular", "P" + s + ",4," + (3 + s) + ",100,extravascular");
  }
  await page.locator("#upload-input").setInputFiles({ name: "sparse.csv", mimeType: "text/csv", buffer: Buffer.from(rows.join("\n") + "\n", "utf8") });
  await page.waitForSelector("#qc-card:not([hidden])");
  await page.locator('.tab-button[data-tab="profiles"]').click();
  await page.waitForSelector(".pv-thumb[data-id]");
  await page.waitForSelector("#pv-chart .main-svg");
  await page.waitForTimeout(500);
}

async function prepareResultsCode(page) {
  await prepareResults(page, "params");
  await page.locator("#rs-code-wrap").evaluate((d) => { d.open = true; });
  await page.locator("#rs-code").scrollIntoViewIfNeeded();
  await page.waitForTimeout(300);
}

(async () => {
  const chromium = loadChromium();
  let started = null;
  let url = process.env.OPNCA_APP_URL;
  if (!url) {
    started = await startApp();
    url = started.url;
  }
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch(
    process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}
  );
  try {
    const only = process.env.SHOT_ONLY ? process.env.SHOT_ONLY.split(",") : null;
    for (const shot of SHOTS) {
      if (only && only.indexOf(shot.name) === -1) { continue; }
      const context = await browser.newContext({
        colorScheme: shot.scheme,
        viewport: { width: shot.width, height: shot.height },
        reducedMotion: "reduce"
      });
      const page = await context.newPage();
      await page.goto(url);
      await page.waitForSelector("#preview-card:not([hidden])");
      await shot.prepare(page);
      await page.evaluate(() => window.scrollTo(0, 0));
      // Park the pointer in the corner so no card shows a hover state.
      await page.mouse.move(1, 1);
      await page.waitForTimeout(150);
      await page.screenshot({ path: path.join(OUT, shot.name + ".png"), fullPage: true });
      await context.close();
      console.log("wrote", shot.name + ".png");
    }
  } finally {
    await browser.close();
    if (started) {
      stopApp(started.process);
    }
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
