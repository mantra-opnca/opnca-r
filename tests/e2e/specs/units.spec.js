// Unit labels (opnca-r#32): three text inputs on the Data view, defaulting to ng/mL, h and mg.
// They are labels only; they travel with the analysis, label the results and the generated
// code, and never change a value.
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

test.describe.configure({ mode: "serial" });

let app;

test.beforeAll(async () => { app = await startApp(); });
test.afterAll(() => { stopApp(app.process); });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

async function fillUnits(page, units) {
  await page.locator("#unit-concentration").fill(units.concentration);
  await page.locator("#unit-time").fill(units.time);
  await page.locator("#unit-dose").fill(units.dose);
}

test("the Data view offers the three labels at their defaults", async ({ page }) => {
  await page.goto(app.url);
  await expect(page.locator("#unit-labels")).toBeVisible();
  await expect(page.locator("#unit-concentration")).toHaveValue("ng/mL");
  await expect(page.locator("#unit-time")).toHaveValue("h");
  await expect(page.locator("#unit-dose")).toHaveValue("mg");
  await expect(page.locator("#unit-labels-note")).toContainText("Default labels");
  await expect(page.locator("#unit-labels-reset")).toBeHidden();
  await nav(page, "codegen");
  await expect(page.locator("#codegen-output")).not.toContainText("opnca_units");
});

test("declared labels reach the generated call, the results and the axis titles", async ({ page }) => {
  test.setTimeout(120000);
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#mapping-card")).toBeVisible();
  await fillUnits(page, { concentration: "nmol/L", time: "day", dose: "µg/kg" });
  await expect(page.locator("#unit-labels-note")).toContainText("No value is converted");
  await expect(page.locator("#unit-labels-reset")).toBeVisible();

  await nav(page, "codegen");
  await expect(page.locator("#codegen-output")).toContainText(
    'units = opnca_units(concentration = "nmol/L", time = "day", dose = "µg/kg")'
  );
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });

  const seen = await page.evaluate(() => {
    const byMetric = {};
    window.opncaResults.rows.forEach((r) => { byMetric[r.metric] = r.unit; });
    return { byMetric, units: window.opncaResults.config.units };
  });
  expect(seen.units).toEqual({ concentration: "nmol/L", time: "day", dose: "µg/kg" });
  expect(seen.byMetric.cmax).toBe("nmol/L");
  expect(seen.byMetric.auclast).toBe("nmol/L*day");
  expect(seen.byMetric.lambda_z).toBe("1/day");
  expect(seen.byMetric.half_life).toBe("day");

  // A chart drawn from the run names the declared labels in its axis titles.
  const title = await page.evaluate(() => window.opncaPlotTheme.axisTitle("Time", "time", window.opncaResults.config.units));
  expect(title).toBe("Time (day)");
  await settle(page);
  expect((await checkInvariants(page, monitor, {})).problems).toEqual([]);
});

test("an invalid label is explained and blocks the run, and the defaults can be restored", async ({ page }) => {
  await page.goto(app.url);
  await expect(page.locator("#mapping-card")).toBeVisible();
  await page.locator("#unit-time").fill("   ");
  await expect(page.locator("#unit-labels-note")).toContainText("must not be empty");
  await expect(page.locator("#unit-time")).toHaveAttribute("aria-invalid", "true");
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#status")).toContainText("must not be empty");

  await nav(page, "data");
  await fillUnits(page, { concentration: "mg/L", time: "min", dose: "mg" });
  await page.locator("#unit-labels-reset").click();
  await expect(page.locator("#unit-concentration")).toHaveValue("ng/mL");
  await expect(page.locator("#unit-time")).toHaveValue("h");
  await expect(page.locator("#unit-labels-note")).toContainText("Default labels");
});

test("the labels are remembered for the dataset after a reload", async ({ page }) => {
  await page.goto(app.url);
  await expect(page.locator("#mapping-card")).toBeVisible();
  await fillUnits(page, { concentration: "µg/L", time: "min", dose: "mg/kg" });
  await page.reload();
  await expect(page.locator("#mapping-card")).toBeVisible();
  await expect(page.locator("#unit-concentration")).toHaveValue("µg/L");
  await expect(page.locator("#unit-time")).toHaveValue("min");
  await expect(page.locator("#unit-dose")).toHaveValue("mg/kg");
  await page.locator("#unit-labels-reset").click();
});
