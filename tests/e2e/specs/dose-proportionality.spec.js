// The dose-proportionality view (opnca-r#31).
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

test.describe.configure({ mode: "serial" });

let app;
test.beforeAll(async () => { app = await startApp(); });
test.afterAll(() => { stopApp(app.process); });

// The settings groups start collapsed; open them as a user would.
async function openSettings(page) {
  await page.locator("#dp-form details").evaluateAll((all) => all.forEach((d) => { d.open = true; }));
}

async function openDemo(page) {
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  await page.locator('[data-demo="dose_proportionality_sample.csv"]').click();
  await expect(page.locator("#view-title")).toHaveText("Dose proportionality");
  return monitor;
}

test("the demo opens the view with its columns prefilled", async ({ page }) => {
  await openDemo(page);
  await expect(page.locator('#dp-form select[name="subject"]')).toHaveValue("SUBJECT_ID");
  await expect(page.locator('#dp-form select[name="dose"]')).toHaveValue("DOSE");
  await expect(page.locator('#dp-form select[name="exposure"]')).toHaveValue("METRIC_VALUE");
  await expect(page.locator("#dp-code-output")).toContainText("opnca_dose_proportionality(");
  await expect(page.locator("#dp-code-output")).not.toContainText("lower_limit");
});

test("a run shows both decisions, the model, the charts and the tables", async ({ page }) => {
  const monitor = await openDemo(page);
  await page.locator("#dp-run").click();
  await expect(page.locator("#dp-result")).toBeVisible();

  const strict = page.locator("#dp-decisions .dp-decision").nth(0);
  const liberal = page.locator("#dp-decisions .dp-decision").nth(1);
  await expect(strict.locator("h4")).toHaveText("Strict criterion");
  await expect(liberal.locator("h4")).toHaveText("Liberal criterion");
  await expect(strict).toContainText("0.8 to 1.25");
  await expect(liberal).toContainText("0.5 to 2");
  // The bundled data are sub-proportional: the strict criterion fails, the liberal one passes.
  await expect(strict).toContainText("Not dose proportional");
  await expect(strict).toHaveClass(/dp-fail/);
  await expect(liberal).toContainText("Dose proportional");
  await expect(liberal).not.toContainText("Not dose proportional");
  await expect(liberal).toHaveClass(/dp-pass/);

  await expect(page.locator("#dp-cards")).toContainText("Power model");
  await expect(page.locator("#dp-cards")).toContainText("Model adequacy");
  await expect(page.locator("#dp-cards")).toContainText("Across the dose range");
  for (const id of ["power", "normalized", "elasticity"]) {
    await expect(page.locator("#dp-chart-" + id + " .main-svg").first()).toBeVisible();
  }
  await expect(page.locator("#dp-chart-power")).toContainText("Reference: β = 1 (not fitted)");

  await expect(page.locator("#dp-tables [role=\"tab\"]")).toHaveCount(3);
  await page.locator("#dp-tables [role=\"tab\"]", { hasText: "Cohorts" }).click();
  const panel = page.locator('#dp-tables [role="tabpanel"]:not([hidden])');
  await expect(panel.locator("table tbody tr").first()).toBeVisible();
  await expect(panel).toContainText("geometric_mean_metric");
  // The decisions table is reachable too, and carries a reason for any unavailable value.
  await page.locator('#dp-tables [role="tab"]', { hasText: "Model and decisions" }).click();
  await expect(page.locator('#dp-tables [role="tabpanel"]:not([hidden])')).toContainText("strict_classification");

  // Published for the Export view.
  await page.locator('.tab-button[data-tab="export"]').click();
  await expect(page.locator("#ex-adv-list")).toContainText("Dose proportionality");

  await settle(page);
  expect((await checkInvariants(page, monitor, {})).problems).toEqual([]);
});

test("non-default settings change the generated call and the decision", async ({ page }) => {
  await openDemo(page);
  await openSettings(page);
  await page.locator('#dp-form input[name="lower_limit"]').fill("0.5");
  await page.locator('#dp-form input[name="min_dose"]').fill("25");
  await expect(page.locator("#dp-code-output")).toContainText("lower_limit = 0.5");
  await expect(page.locator("#dp-code-output")).toContainText("min_dose = 25");
  await page.locator("#dp-run").click();
  await expect(page.locator("#dp-result")).toBeVisible();
  await expect(page.locator("#dp-decisions .dp-decision").nth(0)).toContainText("0.5 to 1.25");
  await expect(page.locator("#dp-decisions .dp-decision").nth(0)).toContainText("25 to the highest observed dose");
});

test("results go stale when settings or the data change", async ({ page }) => {
  await openDemo(page);
  await openSettings(page);
  await page.locator("#dp-run").click();
  await expect(page.locator("#dp-result")).toBeVisible();
  await expect(page.locator("#dp-stale")).toBeHidden();
  await page.locator('#dp-form input[name="alpha"]').fill("0.1");
  await expect(page.locator("#dp-stale")).toContainText("settings changed");
  await page.locator("#dp-run").click();
  await expect(page.locator("#dp-stale")).toBeHidden();

  await page.locator('.tab-button[data-tab="data"]').click();
  await page.locator('[data-demo="theoph_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample/);
  await page.locator('.tab-button[data-tab="dose-proportionality"]').click();
  await expect(page.locator("#dp-result")).toBeHidden();
  await expect(page.locator("#dp-empty")).toBeVisible();
});

test("the form works from the keyboard and a rejected input is explained", async ({ page }) => {
  await openDemo(page);
  await openSettings(page);
  await page.locator('#dp-form input[name="min_dose"]').fill("90");
  await page.locator('#dp-form input[name="max_dose"]').fill("20");
  let posts = 0;
  page.on("request", (r) => { if (r.method() === "POST" && /dose-proportionality$/.test(r.url())) { posts += 1; } });
  await page.locator("#dp-run").focus();
  await page.keyboard.press("Enter");
  // The form refuses it at the field (opnca-r#55), before anything is sent, and keeps what was typed.
  await expect(page.locator("#dp-form [data-error-summary]")).toContainText("The decision maximum dose must be above the minimum (90)");
  await expect(page.locator('#dp-form input[name="max_dose"]')).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator('#dp-form input[name="max_dose"]')).toHaveValue("20");
  await expect(page.locator("#status")).toContainText("Fix the highlighted settings");
  expect(posts).toBe(0);
  await expect(page.locator("#dp-result")).toBeHidden();
  // Every control in the form has an accessible name.
  const unnamed = await page.locator("#dp-form select, #dp-form input").evaluateAll((els) =>
    els.filter((e) => !(e.labels && e.labels.length) && !e.getAttribute("aria-label")).length);
  expect(unnamed).toBe(0);
});

test("a table with a non-positive exposure is refused with the reason, not treated as zero", async ({ page }) => {
  await openDemo(page);
  const csv = "SUBJECT_ID,DOSE,METRIC_VALUE\nA,10,0\nB,10,5\nC,20,12\nD,20,11\n";
  await page.locator('.tab-button[data-tab="data"]').click();
  await page.locator("#upload-input").setInputFiles({ name: "zero.csv", mimeType: "text/csv", buffer: Buffer.from(csv, "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await page.locator('.tab-button[data-tab="dose-proportionality"]').click();
  await page.locator("#dp-run").click();
  await expect(page.locator("#status")).toContainText("at or below zero");
});
