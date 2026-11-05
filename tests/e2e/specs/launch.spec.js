// opnca_serve(): a file-backed session with a preset mapping, a locked
// dataset and a launch context (opnca-r#25).
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

// A copy of the cohort demo with a second, decoy time column, so a mapping
// remembered in the browser can disagree with the preset.
const PRELUDE = [
  'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
  "d$ALT_TIME <- d$ACTUAL_TIME * 2",
  "d$LLOQ <- 3",
  "d$QFLAG <- d$CONC < 3",
  'dir.create(file.path(tempdir(), "run", "input"), recursive = TRUE)',
  'path <- file.path(tempdir(), "run", "input", "analysis.csv")',
  "write.csv(d, path, row.names = FALSE)"
].join("\n");

let server;

test.beforeAll(async () => {
  server = await startServe({
    prelude: PRELUDE,
    args: [
      "data_path = path",
      'output_dir = file.path(tempdir(), "run")',
      'label = "Cohort run"',
      'context = list(analyte = "parent", run_id = "r-0042")',
      'mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE", group_by = "DOSE", lloq = "LLOQ", blq = "QFLAG", blq_postdose = "zero")',
      "lock_dataset = TRUE"
    ].join(", ")
  });
});

test.afterAll(async () => {
  expect(await stopServe(server)).toBe(0);
});

test("the header names the dataset and its launch context", async ({ page }) => {
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/Cohort run \(\d+ rows\) · analyte: parent · run_id: r-0042/);
});

test("the preset mapping wins over a mapping remembered in the browser", async ({ page }) => {
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/Cohort run/);
  await page.evaluate(() => {
    window.localStorage.setItem(window.opncaMappingStorageKey(), JSON.stringify({ id: "USUBJID", time: "ALT_TIME", concentration: "CONC", dose: "", group_by: [] }));
  });
  await page.reload();
  await expect(page.locator('[data-mapping-role="time"]')).toHaveValue("ACTUAL_TIME");
  await expect(page.locator('[data-mapping-role="dose"]')).toHaveValue("DOSE");
  // The older single-tuple preset (group_by = "DOSE") opens as the Dose view, with a notice.
  await expect(page.locator("#group-default")).toHaveValue("dose");
  await expect(page.locator("#group-preview")).toContainText("default: Dose.");
  await expect(page.locator("#group-notices")).toContainText("were converted");
  // The observation roles and BLQ rules of the preset arrive too (opnca-r#29).
  await expect(page.locator('[data-mapping-role="lloq"]')).toHaveValue("LLOQ");
  await expect(page.locator('[data-mapping-role="blq"]')).toHaveValue("QFLAG");
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await expect(page.locator('select[name="blq_postdose"]')).toHaveValue("zero");
  await expect(page.locator("#codegen-output")).toContainText('blq = "QFLAG"');
  await page.locator('.tab-button[data-tab="data"]').click();

  // A choice made in the session sticks, even across an exclusion edit.
  await page.locator('[data-mapping-role="time"]').selectOption("ALT_TIME");
  await page.evaluate(() => window.opncaRefreshSchema());
  await expect(page.locator('[data-mapping-role="time"]')).toHaveValue("ALT_TIME");
});

test("a locked dataset shows no upload or demo controls", async ({ page }) => {
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/Cohort run/);
  await expect(page.locator("#load-options")).toBeHidden();
  await expect(page.locator("#upload-input")).toBeHidden();
  await expect(page.locator("[data-demo]")).toHaveCount(0);
  const status = await page.evaluate(async () => (await fetch(window.opncaApi.url("/api/v1/datasets/demo/theoph_sample.csv"), { method: "POST" })).status);
  expect(status).toBe(403);
});
