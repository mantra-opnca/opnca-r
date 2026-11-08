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

test("opens on the Data view with the demo dataset already loaded", async ({ page }) => {
  await page.goto(baseUrl);
  await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample\.csv/);
  await expect(page.locator("#view-title")).toHaveText("Data");
  await expect(page.locator('[data-demo="cohort_sample.csv"]')).toBeVisible();
  await expect(page.locator("#mapping-card")).toBeVisible();
  await expect(page.locator("#data-preview tbody tr").first()).toBeVisible();
});

test("column mapping is shared with the other views and the theme switch works", async ({ page }) => {
  await page.goto(baseUrl);
  await expect(page.locator('[data-mapping-role="id"]')).toHaveValue("USUBJID");
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await expect(page).toHaveURL(/#\/codegen$/);
  await expect(page.locator("#view-title")).toHaveText("Analyze");
  await expect(page.locator('#codegen-form select[name="id"]')).toHaveValue("USUBJID");
  await page.locator("#theme-toggle").click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "light");
});

test("profile viewer draws the terminal regression, and log scale and line toggles work", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('.tab-button[data-tab="profiles"]').click();
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await expect(page.locator("#pv-chart .main-svg").first()).toBeVisible();
  await expect(page.locator("#pv-summary")).toContainText("Half-life");
  await expect(page.locator("#pv-chart")).toContainText("Terminal regression");

  const logToggle = page.locator("#pv-log");
  await logToggle.click();
  await expect(logToggle).toHaveAttribute("aria-pressed", "true");

  const lineToggle = page.locator("#pv-line");
  await lineToggle.click();
  await expect(lineToggle).toHaveAttribute("aria-pressed", "false");
  await expect(page.locator("#pv-chart")).not.toContainText("Terminal regression");
});

test("steps through profiles, and a stricter terminal rule is reflected on every profile", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);
  await page.locator('.tab-button[data-tab="profiles"]').click();

  const profileSelect = page.locator("#pv-selector select");
  await expect(profileSelect).toBeVisible();
  const first = await profileSelect.inputValue();
  await page.getByRole("button", { name: "Next →" }).click();
  await expect(profileSelect).not.toHaveValue(first);
  await expect(page.locator("#pv-summary")).toContainText(await profileSelect.inputValue());

  await expect(page.locator("#pv-counts")).toContainText(/\d+ of \d+ profiles have a terminal phase/);
  await page.locator('#pv-rules [data-rule="min_points"]').fill("99");
  await expect(page.locator("#pv-summary")).toContainText("No terminal phase");
  await expect(page.locator("#pv-counts")).toContainText(/^0 of \d+ profiles/);
  // The same rule is mirrored into the Analyze view's generated code.
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await expect(page.locator("#codegen-output")).toContainText("min_points = 99");
});

test("generates an opnca() call in the code generator and updates it live", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('.tab-button[data-tab="codegen"]').click();

  const output = page.locator("#codegen-output");
  await expect(output).toContainText('id = "USUBJID"');
  await expect(output).toContainText('time = "ACTUAL_TIME"');
  await expect(output).not.toContainText("exclude_tmax");

  await page.locator('#codegen-form input[name="terminal_exclude_tmax"]').check();
  await expect(output).toContainText("exclude_tmax = TRUE");
});

test("running the analysis opens the Results view with a parameter table", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.getByRole("button", { name: "Run analysis" }).click();

  await expect(page.locator("#status")).toHaveText(/Analysis complete\./, { timeout: 15000 });
  await expect(page.locator("#view-title")).toHaveText("Results");
  const table = page.locator("#rs-params table");
  await expect(table).toBeVisible();
  await expect(table).toContainText("Cmax");
  await expect(table).toContainText("\u03bbz");
});

test("a changed terminal-phase rule is used by the analysis", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('input[name="terminal_min_points"]').fill("6");
  await page.getByRole("button", { name: "Run analysis" }).click();
  await expect(page.locator("#status")).toHaveText(/Analysis complete\./, { timeout: 15000 });
  await expect(page.locator("#rs-params table")).toBeVisible();
});

test("summary statistics are computed per parameter", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await page.locator('.tab-button[data-tab="codegen"]').click();
  await page.locator('[data-preset="standard"]').click();
  await page.getByRole("button", { name: "Run analysis" }).click();
  await page.locator("#rs-tab-summary").click();
  const row = page.locator("#rs-summary tbody tr", { hasText: "Cmax" });
  await expect(row).toBeVisible();
  await expect(row.locator("td").nth(1)).toHaveText("6"); // n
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
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.locator('.tab-button[data-tab="morphometry"]').click();
  await page.locator("#morphometry-form > details.tool-settings").first().evaluate((d) => { d.open = true; });
  await page.locator("#morphometry-form details.an-group", { hasText: "MCMC" }).evaluate((d) => { d.open = true; });
  await page.locator('input[name="mcmc_draws"]').fill("5");
  await page.locator('input[name="dense_points"]').fill("10");
  await page.getByRole("button", { name: "Run morphometry" }).click();

  await expect(page.locator("#status")).toHaveText(/Morphometry complete\./, { timeout: 30000 });
  await expect(page.locator("#morphometry-tables")).toContainText("Exposures");
  await expect(page.locator("#morphometry-summary")).toContainText("Subjects");
  await expect(page.locator("#morphometry-chart svg").first()).toBeVisible();
  // One subject: observed points, the reconstruction and its interval, and
  // the tables follow that subject.
  await page.locator("#morphometry-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await expect(page.locator("#morphometry-chart").getByText("Observed").first()).toBeVisible();
  await expect(page.locator("#morphometry-chart").getByText("Interval").first()).toBeVisible();
  const subjects = await page.locator("#morphometry-tables tbody tr td:first-child").allTextContents();
  expect(subjects.length).toBeGreaterThan(0);
  expect(new Set(subjects)).toEqual(new Set(["cohort-03"]));
});

test("runs a cohort-mode FIM analysis on the multi-subject demo dataset", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.locator('.tab-button[data-tab="fim"]').click();
  await page.getByRole("button", { name: "Run FIM analysis" }).click();

  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 60000 });
  await expect(page.locator("#fim-tables")).toContainText("Candidate support");
});

test("FIM's profile mode reveals a profile selector and plots a fitted-curve-vs-observed overlay", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.locator('.tab-button[data-tab="fim"]').click();
  const profileSelector = page.locator("#fim-profile-selector");
  await expect(profileSelector).toBeHidden();

  await page.locator("#fim-mode-select").selectOption("profile");
  await expect(profileSelector).toBeVisible();
  const chip = (name) => profileSelector.locator(".subject-chip", { hasText: name });
  await chip("cohort-03").click();

  await page.getByRole("button", { name: "Run FIM analysis" }).click();
  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 60000 });
  await expect(page.locator("#fim-tables")).toContainText("Compare models");
  await expect(page.locator("#fim-chart svg").first()).toBeVisible();

  // Results are tabs; the first is selected and the others are one click away.
  await expect(page.locator("#fim-tables [role=tab][aria-selected=true]")).toHaveText(/Compare models/);
  await page.locator("#fim-tables [role=tab]", { hasText: "Parameter estimates" }).click();
  await expect(page.locator("#fim-tables [role=tabpanel]:visible")).toBeVisible();

  // Cycling to a different profile (like Morphometry's own selector)
  // re-runs the analysis automatically - no need to click "Run FIM
  // analysis" again - since opnca_fim(mode = "profile") only ever fits
  // one profile per call. Waiting for a second real network call (rather
  // than just re-checking the "complete" status text, which would already
  // match from the first run) is what actually proves this.
  const secondFimCall = page.waitForResponse(
    (response) => response.url().endsWith("/api/v1/jobs") && response.request().method() === "POST",
    { timeout: 60000 }
  );
  await chip("cohort-04").click();
  const response = await secondFimCall;
  const body = await response.json();
  expect(body.data.kind).toBe("fim");
  expect(JSON.parse(response.request().postData()).params.profile_id).toBe("cohort-04");
  await expect(page.locator("#status")).toHaveText(/FIM analysis complete\./, { timeout: 60000 });

  // Revisiting cohort-03 - already fit once above - renders instantly from
  // a client-side cache rather than issuing a third real fit, unlike
  // opnca_fim(mode = "profile") itself, which has no way to return every
  // profile's fit from one call the way Morphometry's own single call
  // already does for every subject.
  let fimRequestCount = 0;
  page.on("request", (request) => {
    if (request.url().endsWith("/api/v1/jobs") && request.method() === "POST") {
      fimRequestCount++;
    }
  });
  await chip("cohort-03").click();
  await expect(page.locator("#status")).toContainText("already-computed FIM result for cohort-03");
  expect(fimRequestCount).toBe(0);
});

test("screens for outliers on the multi-subject demo dataset and marks flagged points on the chart", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.locator('.tab-button[data-tab="outliers"]').click();
  await page.getByRole("button", { name: "Screen for outliers" }).click();

  await expect(page.locator("#status")).toHaveText(/Outlier screening complete\./, { timeout: 30000 });
  await expect(page.locator("#ol-count-1")).not.toHaveText("0");
  await expect(page.locator("#outliers-chart svg").first()).toBeVisible();
  await expect(page.locator("#outliers-tables [role=tab]", { hasText: "Point rule hits" })).toBeVisible();
});

test("applying Tier 1 exclusions from Outliers makes the new column available on the NCA tab", async ({ page }) => {
  await page.goto(baseUrl);
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

  await page.locator('.tab-button[data-tab="outliers"]').click();
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(page.locator("#status")).toHaveText(/Outlier screening complete\./, { timeout: 30000 });

  const applyButton = page.getByRole("button", { name: "Exclude these points" });
  await expect(applyButton).toBeEnabled();
  await applyButton.click();
  await expect(page.locator("#outliers-exclusions")).toContainText(/\d+ observations? (is|are) excluded \(.*rule: tier 1/);

  await page.locator('.tab-button[data-tab="codegen"]').click();
  await expect(page.locator('#codegen-form select[name="excluded"]')).toHaveValue("OPNCA_EXCLUDED");

  await page.locator('.tab-button[data-tab="outliers"]').click();
  await page.getByRole("button", { name: "Restore all exclusions" }).click();
  await expect(page.locator("#outliers-exclusions")).toContainText("No observations are excluded.");
});

test("rejects a request whose Host header does not match the loopback authority", async ({ page, request }) => {
  await page.goto(baseUrl);
  const url = new URL(baseUrl);
  const response = await request.get(`http://${url.host}/api/v1/health`, {
    headers: { Host: "evil.example.com" }
  });
  expect(response.status()).toBe(400);
});
