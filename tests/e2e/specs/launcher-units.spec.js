// Launcher-declared unit labels (opnca-r#56): a preset `units` key opens the three fields
// filled and read-only ("set by the launcher"), the server refuses other labels, and a session
// that requires the labels leaves them empty until they are typed.
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

const prelude = [
  'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
  'path <- file.path(tempdir(), "analysis.csv")',
  "write.csv(d, path, row.names = FALSE)"
].join("\n");

const servers = [];
async function serve(args) {
  const s = await startServe({ prelude, args: "data_path = path" + (args ? ", " + args : "") });
  servers.push(s);
  return s;
}
test.afterAll(async () => {
  for (const s of servers) await stopServe(s);
});

const UG = 'list(concentration = "ug/L", time = "min", dose = "ug")';
const fields = ["#unit-concentration", "#unit-time", "#unit-dose"];

async function calculate(page, units) {
  return page.evaluate(async (units) => {
    const body = {
      id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE",
      blq_predose: "zero", blq_postdose: "exclude", blq_terminal: "exclude", metrics: ["cmax", "auclast"]
    };
    if (units) body.units = units;
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/calculate"), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
    });
    const json = await r.json();
    return { status: r.status, code: json.error && json.error.code, data: json.data };
  }, units);
}

test("preset units open read-only, say who set them, and label the results", async ({ page }) => {
  const s = await serve("mapping = list(units = " + UG + ")");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);

  await expect(page.locator("#unit-concentration")).toHaveValue("ug/L");
  await expect(page.locator("#unit-time")).toHaveValue("min");
  await expect(page.locator("#unit-dose")).toHaveValue("ug");
  for (const f of fields) {
    await expect(page.locator(f)).toHaveJSProperty("readOnly", true);
    await expect(page.locator(f).locator("xpath=..").locator(".unit-locked-tag")).toBeVisible();
    await expect(page.locator(f).locator("xpath=..").locator(".unit-locked-tag")).toHaveText(/set by the launcher/);
  }
  await expect(page.locator("#unit-labels-note")).toContainText("Set by the launcher");
  await expect(page.locator("#unit-labels-reset")).toBeHidden();

  // The generated code states the declared labels even though they are not the defaults' words.
  await nav(page, "codegen");
  await expect(page.locator("#codegen-output")).toContainText(
    'units = opnca_units(concentration = "ug/L", time = "min", dose = "ug")'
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
  expect(seen.units).toEqual({ concentration: "ug/L", time: "min", dose: "ug" });
  expect(seen.byMetric.cmax).toBe("ug/L");
  expect(seen.byMetric.auclast).toBe("ug/L*min");

  // The server enforces what the page shows.
  const other = await calculate(page, { concentration: "ng/mL", time: "h", dose: "mg" });
  expect(other.status).toBe(400);
  expect(other.code).toBe("UNITS_LOCKED");
  const invalid = await calculate(page, { concentration: "", time: "min", dose: "ug" });
  expect(invalid.status).toBe(400);
  expect(invalid.code).toBe("INVALID_UNITS");
  const none = await calculate(page, null);
  expect(none.status).toBe(200);
});

test("a session without declared units keeps the editable defaults", async ({ page }) => {
  const s = await serve("");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await expect(page.locator("#unit-concentration")).toHaveValue("ng/mL");
  for (const f of fields) {
    await expect(page.locator(f)).toHaveJSProperty("readOnly", false);
  }
  await expect(page.locator(".unit-locked-tag")).toHaveCount(0);
  await page.locator("#unit-time").fill("day");
  await expect(page.locator("#unit-labels-reset")).toBeVisible();
});

test("require_explicit_units leaves the fields empty and Calculate waits until they are typed", async ({ page }) => {
  const s = await serve("require_explicit_units = TRUE");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  for (const f of fields) {
    await expect(page.locator(f)).toHaveValue("");
  }
  await expect(page.locator("#unit-labels-note")).toContainText("none is assumed");
  await expect(page.locator("#unit-labels-reset")).toBeHidden();

  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText("unit labels");

  const refused = await calculate(page, null);
  expect(refused.status).toBe(400);
  expect(refused.code).toBe("UNITS_REQUIRED");

  await nav(page, "data");
  await page.locator("#unit-concentration").fill("ng/mL");
  await page.locator("#unit-time").fill("h");
  await expect(page.locator("#unit-labels-note")).toContainText("must not be empty");
  await page.locator("#unit-dose").fill("mg");
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  // The default words, typed, are a choice, and the code states them.
  await expect(page.locator("#codegen-output")).toContainText(
    'units = opnca_units(concentration = "ng/mL", time = "h", dose = "mg")'
  );
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
});

test("a preset satisfies require_explicit_units, so Calculate is not held back", async ({ page }) => {
  const s = await serve("require_explicit_units = TRUE, mapping = list(units = " + UG + ")");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await expect(page.locator("#unit-concentration")).toHaveValue("ug/L");
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-preview")).toBeEnabled();
});
