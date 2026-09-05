const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");

test.describe.configure({ mode: "serial" });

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

test("loads with the demo dataset already in the header", async ({ page }) => {
  await page.goto(baseUrl);
  await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample\.csv/);
  await expect(page.locator("#demo-select")).toBeVisible();
});

test("plots profiles for the default dataset, with working log-scale and table toggles", async ({ page }) => {
  await page.goto(baseUrl);
  await page.getByRole("button", { name: "Plot profiles" }).click();
  await expect(page.locator("#status")).toHaveText(/Loaded \d+ points\./);
  await expect(page.locator("#profiles-chart svg").first()).toBeVisible();

  const logToggle = page.getByRole("button", { name: "Log scale" });
  await logToggle.click();
  await expect(logToggle).toHaveAttribute("aria-pressed", "true");

  const tableToggle = page.getByRole("button", { name: "View as table" });
  await tableToggle.click();
  await expect(tableToggle).toHaveAttribute("aria-pressed", "true");
  await expect(page.locator("#profiles-table tbody tr").first()).toBeVisible();
});

test("generates an opnca() call in the code generator and updates it live", async ({ page }) => {
  await page.goto(baseUrl);
  await page.getByRole("button", { name: "Code Generator" }).click();

  const output = page.locator("#codegen-output");
  await expect(output).toContainText('id = "USUBJID"');
  await expect(output).toContainText('time = "ACTUAL_TIME"');
  await expect(output).not.toContainText("exclude_tmax");

  await page.getByLabel("Exclude Tmax and earlier").check();
  await expect(output).toContainText("exclude_tmax = TRUE");
});

test("code generator's preview runs a real opnca() call and shows a results table", async ({ page }) => {
  await page.goto(baseUrl);
  await page.getByRole("button", { name: "Code Generator" }).click();
  await page.getByRole("button", { name: "Preview results" }).click();

  await expect(page.locator("#status")).toHaveText(/Preview complete\./, { timeout: 15000 });
  const preview = page.locator("#codegen-preview-wrapper table");
  await expect(preview).toBeVisible();
  await expect(preview).toContainText("cmax");
  await expect(preview).toContainText("lambda_z");
});

test("code generator's preview reflects a changed terminal-phase rule", async ({ page }) => {
  await page.goto(baseUrl);
  await page.getByRole("button", { name: "Code Generator" }).click();
  await page.locator('input[name="terminal_min_points"]').fill("6");
  await page.getByRole("button", { name: "Preview results" }).click();
  await expect(page.locator("#status")).toHaveText(/Preview complete\./, { timeout: 15000 });
  await expect(page.locator("#codegen-preview-wrapper table")).toBeVisible();
});

test("uploading a CSV replaces the loaded dataset", async ({ page }) => {
  await page.goto(baseUrl);
  await page.setInputFiles("#upload-input", {
    name: "custom.csv",
    mimeType: "text/csv",
    buffer: Buffer.from("USUBJID,ACTUAL_TIME,CONC\nS1,0,0\nS1,1,5.2\nS1,2,3.1\n")
  });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file \(3 rows\)/);
});

test("runs cohort morphometry on the multi-subject demo dataset", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator("#demo-select").selectOption("cohort_sample.csv");
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.getByRole("button", { name: "Morphometry" }).click();
  await page.locator('input[name="mcmc_draws"]').fill("5");
  await page.locator('input[name="dense_points"]').fill("10");
  await page.getByRole("button", { name: "Run morphometry" }).click();

  await expect(page.locator("#status")).toHaveText(/Morphometry complete\./, { timeout: 30000 });
  await expect(page.locator("#morphometry-tables")).toContainText("Exposures");
  await expect(page.locator("#morphometry-chart svg").first()).toBeVisible();
});

test("runs a cohort-mode FIM analysis on the multi-subject demo dataset", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator("#demo-select").selectOption("cohort_sample.csv");
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.getByRole("button", { name: "FIM" }).click();
  await page.getByRole("button", { name: "Run FIM analysis" }).click();

  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 60000 });
  await expect(page.locator("#fim-tables")).toContainText("Candidate support");
});

test("rejects a request whose Host header does not match the loopback authority", async ({ page, request }) => {
  await page.goto(baseUrl);
  const url = new URL(baseUrl);
  const response = await request.get(`http://${url.host}/api/v1/health`, {
    headers: { Host: "evil.example.com" }
  });
  expect(response.status()).toBe(400);
});
