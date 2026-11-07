// "Save to run folder": the server writes a complete run (opnca-r#26).
const fs = require("fs");
const os = require("os");
const path = require("path");
const crypto = require("crypto");
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");
const { startApp, stopApp } = require("../helpers/opnca-app");

test.describe.configure({ mode: "serial" });

const runDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-save-")));
let server;

test.beforeAll(async () => {
  server = await startServe({
    prelude: [
      "run <- " + JSON.stringify(runDir),
      'dir.create(file.path(run, "input"))',
      'file.copy(system.file("extdata", "grouped_sample.csv", package = "opnca"), file.path(run, "input", "analysis.csv"))'
    ].join("\n"),
    args: 'data_path = file.path(run, "input", "analysis.csv"), output_dir = run, lock_dataset = TRUE, ' +
      'mapping = list(group_by = c("COHORT", "ARM"))'
  });
});
test.afterAll(async () => { await stopServe(server); });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();
const sha256 = (file) => crypto.createHash("sha256").update(fs.readFileSync(file)).digest("hex");

async function run(page) {
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
  await nav(page, "export");
}

// The mean concentration-time figures need the time basis chosen (opnca-r#50).
const chooseTimeBasis = (page) => page.locator("#ex-save-mean-time-basis").selectOption("actual");

test("saving writes the run folder, and the saved call states everything the app showed", async ({ page }) => {
  await run(page);
  await expect(page.locator("#ex-save-box")).toBeVisible();

  // The mean figures are refused, not defaulted, until the time basis is chosen; nothing is written.
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("Choose the time");
  expect(fs.existsSync(path.join(runDir, "COMPLETE"))).toBe(false);

  // A figure drawn elsewhere in the app can be saved with the run.
  await nav(page, "results");
  await page.locator("#rs-tab-profiles").click();
  await expect(page.locator("#rs-profile-chart .legend")).toBeVisible();
  await nav(page, "export");
  await expect(page.locator("#ex-save-extra label", { hasText: "Results: profile overlay" })).toBeVisible();
  await page.locator("#ex-save-extra label", { hasText: "Results: profile overlay" }).locator("input").check();
  await chooseTimeBasis(page);
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("Saved", { timeout: 60000 });

  for (const f of ["COMPLETE", "analysis.R", "analysis-record.json", "artifacts.json", "results/opnca-parameters-wide.csv",
    "results/figures/profiles-linear.png", "results/figures/profiles-log.png",
    "results/figures/mean-linear.png", "results/figures/mean-log.png", "results/opnca-mean-profiles.csv",
    "results/figures/fig-results-overlay.png"]) {
    expect(fs.existsSync(path.join(runDir, f)), f).toBe(true);
  }
  const record = JSON.parse(fs.readFileSync(path.join(runDir, "analysis-record.json"), "utf8"));
  expect(record.mean_profiles.time_basis).toBe("actual");
  expect(record.mean_profiles.statistic).toBe("arithmetic");
  expect(record.figures).toContain("results/figures/mean-linear.png");
  const artifacts = JSON.parse(fs.readFileSync(path.join(runDir, "artifacts.json"), "utf8")).artifacts;
  expect(artifacts.some((a) => a.path.startsWith("results/figures/boxplot-"))).toBe(true);
  for (const a of artifacts) {
    expect(sha256(path.join(runDir, a.path)), a.path).toBe(a.sha256);
  }

  // The browser shows what differs from opnca()'s defaults; the saved call states every
  // option the run used (opnca-r#46). So each argument the app showed is in analysis.R
  // with the same value, and analysis.R adds the rest. model and terminal are spelled out
  // in full there, so they are checked by their constructor and values.
  const browserCall = await page.evaluate(() => window.opncaResults.call);
  const script = fs.readFileSync(path.join(runDir, "analysis.R"), "utf8");
  const start = script.indexOf("fit <- opnca(");
  const serverCall = script.slice(start, script.indexOf("\n)\n", start) + 2);
  const argLines = (call) => call.split("\n").map((l) => l.replace(/,$/, "")).filter((l) => /^ {2}\w+ = /.test(l));
  const saved = new Set(argLines(serverCall));
  const shown = argLines(browserCall);
  expect(shown.length).toBeGreaterThan(3);
  for (const line of shown) {
    if (/^ {2}(model|terminal) = /.test(line)) continue;
    expect(saved.has(line), "saved call lacks: " + line).toBe(true);
  }
  expect(argLines(serverCall).length).toBeGreaterThan(shown.length);
  for (const name of ["integration", "missingness", "iv_bolus_c0", "aumc_linear_rule", "imputation", "terminal"]) {
    expect(serverCall, name).toMatch(new RegExp("\\n {2}" + name + " = "));
  }
  const shownModel = shown.find((l) => /^ {2}model = /.test(l));
  if (shownModel) {
    const method = /blq_model\("([^"]+)"\)/.exec(shownModel)[1];
    expect(serverCall).toContain('blq_model(method = "' + method + '"');
  }

  // A second save is refused unless asked to replace the run.
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("already holds a saved run");
  await page.locator("#ex-save-overwrite").check();
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("Saved");
});

test("the mean figures can be left out of a saved run", async ({ page }) => {
  await run(page);
  await page.locator("#ex-save-mean").uncheck();
  await page.locator("#ex-save-overwrite").check();
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("Saved", { timeout: 60000 });
  expect(fs.existsSync(path.join(runDir, "results", "figures", "mean-linear.png"))).toBe(false);
  expect(fs.existsSync(path.join(runDir, "results", "opnca-mean-profiles.csv"))).toBe(false);
  expect(JSON.parse(fs.readFileSync(path.join(runDir, "analysis-record.json"), "utf8")).mean_profiles).toBeUndefined();
});

test("a result made stale by an exclusion is not saved", async ({ page }) => {
  await run(page);
  await page.evaluate(async () => {
    await window.opncaApi.postJson("/api/v1/dataset/exclude", { id: "USUBJID", time: "ACTUAL_TIME", point_ids: ["S03"], point_times: [1], source: "manual" });
  });
  await page.locator("#ex-save-overwrite").check();
  await chooseTimeBasis(page);
  await page.locator("#ex-save").click();
  await expect(page.locator("#ex-save-status")).toContainText("Run the analysis again");
});

test("an ordinary opnca_app() session has no Save to run folder", async ({ page }) => {
  const app = await startApp();
  try {
    await page.goto(app.url);
    await nav(page, "codegen");
    await page.locator("#codegen-preview").click();
    await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
    await nav(page, "export");
    await expect(page.locator("#ex-record")).toBeVisible();
    await expect(page.locator("#ex-save-box")).toBeHidden();
    const status = await page.evaluate(async () => (await fetch(window.opncaApi.url("/api/v1/export/save"), { method: "POST", body: "{}" })).status);
    expect(status).toBe(404);
  } finally {
    stopApp(app.process);
  }
});

test.describe("a session that may not replace a saved run (opnca-r#41)", () => {
  const lockedDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-immutable-")));
  let immutable;

  test.beforeAll(async () => {
    immutable = await startServe({
      prelude: [
        "run <- " + JSON.stringify(lockedDir),
        'dir.create(file.path(run, "input"))',
        'file.copy(system.file("extdata", "grouped_sample.csv", package = "opnca"), file.path(run, "input", "analysis.csv"))'
      ].join("\n"),
      args: 'data_path = file.path(run, "input", "analysis.csv"), output_dir = run, lock_dataset = TRUE, allow_overwrite = FALSE'
    });
  });
  test.afterAll(async () => { await stopServe(immutable); });

  test("there is no replace option, the saved run goes read-only, and a forged overwrite is refused", async ({ page }) => {
    await page.goto(immutable.url);
    await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
    await nav(page, "codegen");
    await page.locator('[data-preset="standard"]').click();
    await expect(page.locator("#codegen-preview")).toBeEnabled();
    await page.locator("#codegen-preview").click();
    await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
    await nav(page, "export");

    await expect(page.locator("#ex-save-box")).toBeVisible();
    await expect(page.locator("#ex-save-overwrite")).toHaveCount(1);
    await expect(page.locator("#ex-save-overwrite")).toBeHidden();
    await expect(page.locator("#ex-save-overwrite-label")).toBeHidden();

    await chooseTimeBasis(page);
    await page.locator("#ex-save").click();
    await expect(page.locator("#ex-save-status")).toContainText("Saved", { timeout: 60000 });
    await expect(page.locator("#ex-save-status")).toContainText("start a new run to change it");
    await expect(page.locator("#ex-save")).toBeDisabled();

    const artifacts = JSON.parse(fs.readFileSync(path.join(lockedDir, "artifacts.json"), "utf8")).artifacts;
    const before = artifacts.map((a) => sha256(path.join(lockedDir, a.path)));

    // A request that asks to replace the run anyway, as a proxy-less client could send.
    const forged = await page.evaluate(async (configId) => {
      const r = await fetch(window.opncaApi.url("/api/v1/export/save"), {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ config_id: configId, overwrite: true, figure_names: [], figure_formats: [], figure_data: [] })
      });
      return { status: r.status, body: await r.json() };
    }, await page.evaluate(() => window.opncaResults.configId));
    expect(forged.status).toBe(409);
    expect(forged.body.error.code).toBe("ALREADY_SAVED");
    expect(artifacts.map((a) => sha256(path.join(lockedDir, a.path)))).toEqual(before);
  });
});
