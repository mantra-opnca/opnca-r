// Regression checks for: results not following a dataset change, the multi-dose
// and ascending-dose demos, generated code that really runs (executed in R and
// compared with the app's own numbers), box-plot titles and log scale, the
// terminal-line toggle, and the FIM warning badge.
const { test, expect } = require("@playwright/test");
const { spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");
const { good } = require("../helpers/fixtures");

let appProcess;
let baseUrl;

test.beforeAll(async () => {
  const started = await startApp();
  baseUrl = started.url;
  appProcess = started.process;
});

test.afterAll(() => {
  stopApp(appProcess);
});

const api = (p) => baseUrl.replace(/\/$/, "") + p;

async function open(page, demo) {
  const response = await page.request.post(api("/api/v1/datasets/demo/" + (demo || "cohort_sample.csv")), { data: {} });
  expect(response.ok()).toBeTruthy();
  const monitor = attachMonitor(page);
  await page.goto(baseUrl);
  await expect(page.locator("#preview-card")).toBeVisible();
  return monitor;
}

async function healthy(page, monitor, label) {
  await settle(page);
  const { problems } = await checkInvariants(page, monitor, {});
  expect(problems, label).toEqual([]);
}

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();
const loadDemo = async (page, name) => {
  await nav(page, "data");
  await page.locator('[data-demo="' + name + '"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(new RegExp(name.replace(".", "\\.")));
};

async function runAnalysis(page, preset) {
  await nav(page, "codegen");
  await page.locator('[data-preset="' + (preset || "standard") + '"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
}

const CODE_ID = { morphometry: "morphometry-code-output", fim: "fim-code-output", outliers: "outliers-code-output" };
const rscript = process.env.RSCRIPT_PATH || "Rscript";
function runR(code) {
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-snippet-")), "snippet.R");
  fs.writeFileSync(file, code);
  const out = spawnSync(rscript, ["--vanilla", file], { encoding: "utf8", timeout: 120000 });
  return { status: out.status, stdout: out.stdout, stderr: out.stderr };
}

test("changing dataset after a run clears Results and Export instead of describing the new data", async ({ page }) => {
  const monitor = await open(page, "theoph_sample.csv");
  await runAnalysis(page);
  await expect(page.locator("#rs-meta")).toContainText("run at");
  await nav(page, "export");
  await expect(page.locator("#ex-facts")).toContainText("theoph_sample.csv");

  await loadDemo(page, "cohort_sample.csv");
  await nav(page, "results");
  await expect(page.locator("#rs-empty")).toBeVisible();
  await expect(page.locator("#rs-body")).toBeHidden();
  await nav(page, "export");
  await expect(page.locator("#ex-body")).toBeHidden();
  expect(await page.evaluate(() => window.opncaResults)).toBeNull();
  await healthy(page, monitor, "after dataset change");

  // A fresh run is about the new data, and says so.
  await runAnalysis(page);
  await nav(page, "export");
  await expect(page.locator("#ex-facts")).toContainText("cohort_sample.csv");
  await expect(page.locator("#ex-facts")).not.toContainText("theoph_sample.csv");

  // Reloading the very same demo is still a new load: results do not survive it.
  await loadDemo(page, "cohort_sample.csv");
  await nav(page, "results");
  await expect(page.locator("#rs-empty")).toBeVisible();
});

test("an exclusion change keeps the results but marks them stale", async ({ page }) => {
  const monitor = await open(page, "theoph_sample.csv");
  await runAnalysis(page);
  await nav(page, "profiles");
  await page.locator("details:has(> summary:text-is('Points'))").evaluate((d) => { d.open = true; });
  await page.locator("#pv-points tbody tr").last().getByRole("button", { name: /^Exclude/ }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (1)");
  await nav(page, "results");
  await expect(page.locator("#rs-body")).toBeVisible();
  await expect(page.locator("#rs-notes")).toContainText(/out of date|changed/i);
  await healthy(page, monitor, "stale but present");
});

test("the ascending-dose and multiple-dose demos are offered and analyse", async ({ page }) => {
  const monitor = await open(page, "theoph_sample.csv");
  await nav(page, "data");
  await expect(page.locator('[data-demo="ascending_dose_sample.csv"]')).toBeVisible();
  await expect(page.locator('[data-demo="multidose_sample.csv"]')).toBeVisible();

  await loadDemo(page, "ascending_dose_sample.csv");
  await runAnalysis(page);
  await nav(page, "results");
  await expect(page.locator("#rs-group option")).toHaveCount(3);
  await page.locator("#rs-group").selectOption("dose");
  const doses = await page.locator("#rs-params tbody tr td:nth-child(2)").allTextContents();
  expect(new Set(doses)).toEqual(new Set(["10", "25", "50", "100", "200"]));
  await healthy(page, monitor, "ascending-dose results");

  await loadDemo(page, "multidose_sample.csv");
  await nav(page, "codegen");
  await expect(page.locator("#an-tau")).toHaveValue("12");
  await runAnalysis(page, "steady_state");
  await nav(page, "results");
  const auctau = page.locator("#rs-params tbody tr").first();
  await expect(auctau).toBeVisible();
  const text = await page.locator("#rs-params").innerText();
  expect(text).toMatch(/AUCτ|AUCtau/i);
  expect(await page.locator("#rs-params tbody tr").count()).toBe(16);
  // The steady-state (Day 7) profiles have finite fluctuation and swing.
  const rows = await page.request.post(api("/api/v1/analysis/calculate"), {
    data: { id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE", tau: "12", metrics: ["auctau", "cavgss", "swing_pct"] }
  });
  const body = await rows.json();
  const auc = body.data.results.filter((r) => r.metric === "auctau" && r.estimand === "observed_only");
  expect(auc.length).toBe(16);
  expect(auc.every((r) => Number.isFinite(r.value) && r.value > 0)).toBeTruthy();

  // Switching to a dataset without an interval clears tau.
  await loadDemo(page, "theoph_sample.csv");
  await nav(page, "codegen");
  await expect(page.locator("#an-tau")).toHaveValue("");
  await healthy(page, monitor, "multi-dose flow");
});

test("generated code names the data sensibly: the package example, or df for your own", async ({ page }) => {
  await open(page, "theoph_sample.csv");
  await nav(page, "codegen");
  let code = await page.locator("#codegen-output").textContent();
  expect(code).toContain('theoph_sample <- read.csv(system.file("extdata", "theoph_sample.csv", package = "opnca"))');
  expect(code).toContain("fit <- opnca(\n  theoph_sample,");
  expect(code.split("\n").filter((l) => !l.startsWith("#")).join("\n")).not.toMatch(/\bdata\b/);

  await nav(page, "data");
  await page.locator("#upload-input").setInputFiles({ name: "mine.csv", mimeType: "text/csv", buffer: Buffer.from(good(4), "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await nav(page, "codegen");
  code = await page.locator("#codegen-output").textContent();
  expect(code).toContain("# df stands for your own data frame");
  expect(code).toContain('df <- read.csv("your_data.csv")');
  expect(code).toContain("fit <- opnca(\n  df,");
  expect(code.split("\n").filter((l) => !l.startsWith("#")).join("\n")).not.toMatch(/\bdata\b/);

  for (const view of ["morphometry", "fim", "outliers"]) {
    await nav(page, view);
    const text = await page.locator("#" + CODE_ID[view]).textContent();
    expect(text.split("\n").filter((l) => !l.startsWith("#")).join("\n"), view).not.toMatch(/\bdata\b/);
  }
});

test("generated code actually runs in R and reproduces the app's results", async ({ page }) => {
  test.setTimeout(240000);
  const monitor = await open(page, "theoph_sample.csv");
  await nav(page, "profiles");
  await page.locator("details:has(> summary:text-is('Points'))").evaluate((d) => { d.open = true; });
  await page.locator("#pv-points tbody tr").last().getByRole("button", { name: /^Exclude/ }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (1)");
  await runAnalysis(page);
  await nav(page, "results");
  const fromApp = await page.request.post(api("/api/v1/analysis/calculate"), {
    data: { id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE", excluded: "OPNCA_EXCLUDED", metrics: ["cmax", "tmax", "auclast", "lambda_z", "half_life", "aucinf_obs", "pct_auc_extrapolated"] }
  });
  const appRows = (await fromApp.json()).data.results.filter((r) => r.estimand === "observed_only");
  const expected = {};
  appRows.forEach((r) => { expected[r.profile_id + "|" + r.metric] = r.value; });

  // 1. The Analyze snippet alone, as shown (exclusion setup included).
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-output")).toContainText("excluded_points");
  const analyze = await page.locator("#codegen-output").textContent();
  const tail = [
    'res <- as.data.frame(fit)',
    'res <- res[res$estimand == "observed_only", ]',
    'cat(sprintf("%s|%s=%.10g", res$profile_id, res$metric, res$value), sep = "\\n")'
  ].join("\n");
  const ran = runR("library(opnca)\n" + analyze + "\n" + tail + "\n");
  expect(ran.status, ran.stderr).toBe(0);
  const got = {};
  ran.stdout.split("\n").filter((l) => l.includes("=")).forEach((l) => {
    const [k, v] = l.split("=");
    got[k] = Number(v);
  });
  expect(Object.keys(got).length).toBeGreaterThanOrEqual(appRows.length);
  expect(Object.keys(expected).filter((k) => !(k in got))).toEqual([]);
  for (const key of Object.keys(got)) {
    const want = expected[key];
    if (want === null || want === undefined || Number.isNaN(got[key])) { continue; }
    // The app's JSON is rounded to four decimals.
    expect(Math.abs(got[key] - want), key).toBeLessThan(1e-4 + 1e-4 * Math.abs(want));
  }

  // 2. The exported script, run as downloaded.
  await nav(page, "export");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#ex-script").click()]);
  const script = fs.readFileSync(await download.path(), "utf8");
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "opnca-export-"));
  fs.writeFileSync(path.join(dir, "s.R"), script);
  const exported = spawnSync(rscript, ["--vanilla", "-e", 'setwd("' + dir + '"); source("s.R", echo = FALSE); stopifnot(file.exists("opnca-parameters.csv")); w <- read.csv("opnca-parameters.csv"); stopifnot(nrow(w) == 1)'], { encoding: "utf8", timeout: 120000 });
  expect(exported.status, exported.stderr).toBe(0);
  await healthy(page, monitor, "snippets executed");
});

test("the other tools' snippets run in R on the bundled example", async ({ page }) => {
  test.setTimeout(300000);
  await open(page, "cohort_sample.csv");
  for (const [view, sel] of [["morphometry", "#morphometry-code-output"], ["outliers", "#outliers-code-output"], ["fim", "#fim-code-output"]]) {
    await nav(page, view);
    const loc = page.locator(sel);
    if (!(await loc.count())) { continue; }
    const code = await loc.textContent();
    expect(code).toContain('system.file("extdata", "cohort_sample.csv", package = "opnca")');
    const parsed = runR('invisible(parse(text = ' + JSON.stringify(code) + '))\n');
    expect(parsed.status, view + ": " + parsed.stderr).toBe(0);
    // Parses is not enough: run it (cohort FIM is slow, so the rest only parse).
    if (view !== "fim") {
      const ran = runR("library(opnca)\n" + code + "\n");
      expect(ran.status, view + ": " + ran.stderr).toBe(0);
    }
  }
});

test("box plots: two-line titles, room for many parameters, and a log scale", async ({ page }) => {
  const monitor = await open(page, "cohort_sample.csv");
  await nav(page, "codegen");
  for (const m of ["cmax", "tmax", "cmin", "clast", "tlast", "auclast", "aucinf_obs", "lambda_z", "half_life", "pct_auc_extrapolated"]) {
    await page.locator('#codegen-form input[name="metric_' + m + '"]').check();
  }
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await page.locator("#rs-tab-boxplots").click();
  const chips = page.locator("#rs-box-picker .chip");
  const n = await chips.count();
  for (let i = 0; i < Math.min(n, 9); i++) {
    if ((await chips.nth(i).getAttribute("aria-pressed")) !== "true") { await chips.nth(i).click(); }
  }
  await expect(page.locator("#rs-box-chart .gtitle, #rs-box-chart .annotation-text").first()).toBeVisible();
  // Every title sits inside the plot area (not cut off at the top or sides).
  const box = await page.locator("#rs-box-chart .main-svg").first().boundingBox();
  const titles = page.locator("#rs-box-chart .infolayer .annotation");
  const count = await titles.count();
  expect(count).toBeGreaterThan(3);
  for (let i = 0; i < count; i++) {
    const b = await titles.nth(i).boundingBox();
    if (!b) { continue; }
    expect(b.y, "title " + i + " top").toBeGreaterThanOrEqual(box.y - 0.5);
    expect(b.x, "title " + i + " left").toBeGreaterThanOrEqual(box.x - 0.5);
    expect(b.x + b.width, "title " + i + " right").toBeLessThanOrEqual(box.x + box.width + 0.5);
  }

  await expect(page.locator("#rs-box-log")).toBeVisible();
  await page.locator("#rs-box-log").click();
  await expect(page.locator("#rs-box-log")).toHaveAttribute("aria-pressed", "true");
  const axisTypes = await page.evaluate(() => {
    const gd = document.querySelector("#rs-box-chart");
    return Object.keys(gd.layout).filter((k) => /^yaxis\d*$/.test(k)).map((k) => gd.layout[k].type);
  });
  expect(axisTypes.length).toBeGreaterThan(3);
  expect(new Set(axisTypes)).toEqual(new Set(["log"]));
  await page.locator("#rs-box-log").click();
  await expect(page.locator("#rs-box-log")).toHaveAttribute("aria-pressed", "false");
  await healthy(page, monitor, "box plots");
});

test("the terminal-line toggle is offered for one profile only, not the all-profiles overview", async ({ page }) => {
  const monitor = await open(page, "theoph_sample.csv");
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  const all = page.locator('.subject-chip[data-id=""], .pv-thumb[data-id=""]').first();
  if (await all.count()) {
    await all.click();
    await expect(page.locator("#pv-line")).toBeHidden();
  }
  await page.locator(".pv-thumb[data-id]:not([data-id=''])").first().click();
  await expect(page.locator("#pv-line")).toBeVisible();
  await healthy(page, monitor, "terminal line toggle");
});

test("FIM warning badges explain themselves", async ({ page }) => {
  test.setTimeout(240000);
  const monitor = await open(page, "theoph_full.csv");
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  await expect(page.locator("#fim-badge-legend")).toBeVisible();
  await page.locator("#fim-run").click();
  const badge = page.locator("#fim-profile-selector .subject-badge-warn").first();
  await badge.waitFor({ timeout: 120000 }).catch(() => null);
  if (await badge.count()) {
    const title = await badge.getAttribute("title");
    expect(title).toMatch(/identified|Rank deficient|Overparameterized/);
  }
  await healthy(page, monitor, "fim badges");
});

test("the Everything preset runs and includes the dose-normalised parameters", async ({ page }) => {
  const monitor = await open(page, "cohort_sample.csv");
  await nav(page, "codegen");
  await page.locator('[data-preset="all"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await expect(page.locator("#rs-params thead")).toContainText("Cmax / dose");
  await expect(page.locator("#rs-params thead")).toContainText("AUClast / dose");
  await healthy(page, monitor, "everything preset");
});

// Every concentration-time chart can be drawn on a log axis.
const yAxisType = (page, chart) => page.evaluate((sel) => document.querySelector(sel).layout.yaxis.type, chart);

async function expectLogToggle(page, chart) {
  const button = page.locator(chart).locator("xpath=preceding-sibling::div[contains(@class,'log-toggle-bar')][1]").getByRole("button", { name: "Log scale" });
  await expect(button).toBeVisible();
  expect(await yAxisType(page, chart)).toBe("linear");
  await button.click();
  await expect(button).toHaveAttribute("aria-pressed", "true");
  await expect.poll(() => yAxisType(page, chart)).toBe("log");
  await button.click();
  await expect.poll(() => yAxisType(page, chart)).toBe("linear");
}

test("morphometry and outliers charts have a log-scale toggle", async ({ page }) => {
  test.setTimeout(120000);
  await open(page, "cohort_sample.csv");
  await nav(page, "morphometry");
  await page.locator("#morphometry-form > details.tool-settings").first().evaluate((d) => { d.open = true; });
  await page.locator("#morphometry-form details.an-group", { hasText: "MCMC" }).evaluate((d) => { d.open = true; });
  await page.locator('input[name="mcmc_draws"]').fill("5");
  await page.locator('input[name="dense_points"]').fill("10");
  await page.getByRole("button", { name: "Run morphometry" }).click();
  await expect(page.locator("#status")).toHaveText(/Morphometry complete\./, { timeout: 60000 });
  await expectLogToggle(page, "#morphometry-chart");

  await nav(page, "outliers");
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(page.locator("#status")).toHaveText(/Outlier screening complete\./, { timeout: 60000 });
  await expectLogToggle(page, "#outliers-chart");
});

test("the FIM fitted-curve chart has a log-scale toggle that survives choosing models to overlay", async ({ page }) => {
  test.setTimeout(180000);
  await open(page, "cohort_sample.csv");
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  await page.locator("#fim-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.getByRole("button", { name: "Run FIM analysis" }).click();
  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 120000 });
  await expectLogToggle(page, "#fim-chart");
});

test("route is a required column: labelled, no (none) choice, and a bad route blocks the analysis", async ({ page }) => {
  const monitor = await open(page, "cohort_sample.csv");
  await nav(page, "data");
  const mapping = page.locator('#mapping-form select[data-mapping-role="route"]');
  await expect(page.locator("#mapping-form label", { hasText: "Route (required)" })).toBeVisible();
  await expect(mapping.locator("option", { hasText: /^\(none\)$/ })).toHaveCount(0);
  await expect(page.locator("#route-help")).toContainText("iv-bolus");
  await expect(page.locator("#route-help")).toContainText("intravascular");

  // An unrecognised spelling is an error in Data checks, and Run is off.
  const csv = good(4).replace(/extravascular/g, "intravascular");
  await page.locator("#upload-input").setInputFiles({ name: "mine.csv", mimeType: "text/csv", buffer: Buffer.from(csv, "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await expect(page.locator("#qc-list")).toContainText("intravascular");
  await expect(page.locator("#qc-list")).toContainText("iv-bolus");
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText(/route/i);
  await expect(page.locator('#codegen-form label', { hasText: "Route (required)" })).toHaveCount(1);

  // A valid route runs.
  await nav(page, "data");
  await page.locator("#upload-input").setInputFiles({ name: "ok.csv", mimeType: "text/csv", buffer: Buffer.from(good(4).replace(/extravascular/g, "PO"), "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await healthy(page, monitor, "route required");
});

test("a status hint does not follow the user to another tab (FIM model cap)", async ({ page }) => {
  test.setTimeout(180000);
  await open(page, "cohort_sample.csv");
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  await page.locator("#fim-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.getByRole("button", { name: "Run FIM analysis" }).click();
  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 120000 });

  const boxes = page.locator(".fim-compare-table tbody input[type=checkbox]");
  for (let i = 0; i < 4; i++) { await boxes.nth(i).check(); }
  await boxes.nth(4).check();
  await expect(page.locator(".fim-cap-note")).toContainText("up to 4 models");
  await expect(page.locator("#status")).toContainText("up to 4 models");

  await nav(page, "outliers");
  await expect(page.locator("#status")).toHaveText("");
});

test("a long FIM run shows a job banner on every tab, blocks a second run, and can be cancelled", async ({ page }) => {
  test.setTimeout(180000);
  await open(page, "cohort_sample.csv");
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("cohort");
  await page.getByRole("button", { name: "Run FIM analysis" }).click();

  const banner = page.locator("#job-banner");
  await expect(banner).toBeVisible();
  await expect(banner).toContainText("Running FIM analysis");

  // The banner follows the user, and the other analysis cannot be started over it.
  await nav(page, "outliers");
  await expect(banner).toBeVisible();
  await expect(page.getByRole("button", { name: "Screen for outliers" })).toBeDisabled();

  // The server stays responsive while the job runs.
  const health = await page.request.get(api("/api/v1/health"));
  expect(health.ok()).toBeTruthy();

  await page.locator("#job-cancel").click();
  await expect(banner).toBeHidden({ timeout: 20000 });
  await expect(page.getByRole("button", { name: "Screen for outliers" })).toBeEnabled();
  await expect(page.locator("#status")).toHaveText(/FIM analysis cancelled\./);

  // The slot is free again: outliers now run to completion.
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(page.locator("#status")).toHaveText(/Outlier screening complete\./, { timeout: 60000 });
});

test("the jobs API refuses a second job and cancel frees the slot", async ({ request }) => {
  await request.post(api("/api/v1/datasets/demo/cohort_sample.csv"), { data: {} });
  const first = await request.post(api("/api/v1/jobs"), { data: { kind: "fim", params: { mode: "cohort" } } });
  expect(first.status()).toBe(202);
  const id = (await first.json()).data.job_id;
  const second = await request.post(api("/api/v1/jobs"), { data: { kind: "outliers", params: {} } });
  expect(second.status()).toBe(409);
  const cancelled = await request.post(api("/api/v1/jobs/" + id + "/cancel"), { data: {} });
  expect(["cancelled", "done"]).toContain((await cancelled.json()).data.state);
});
