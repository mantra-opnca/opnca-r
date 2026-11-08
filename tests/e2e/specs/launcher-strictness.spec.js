// Launcher sessions that choose nothing for the user, continued (opnca-r#46):
// require_explicit_settings (the BLQ method too), the outlier screening needing the
// BLQ rules, and guess_roles = FALSE.
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

const COHORT = [
  'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
  "d$LLOQ <- 3",
  "d$QFLAG <- d$CONC < 3"
];
const prelude = COHORT.concat([
  'path <- file.path(tempdir(), "analysis.csv")',
  "write.csv(d, path, row.names = FALSE)"
]).join("\n");

const servers = [];
async function serve(args) {
  const s = await startServe({ prelude, args: "data_path = path" + (args ? ", " + args : "") });
  servers.push(s);
  return s;
}
test.afterAll(async () => {
  for (const s of servers) await stopServe(s);
});

const RULES = ["blq_predose", "blq_postdose", "blq_terminal"];
const rule = (page, name) => page.locator('select[name="' + name + '"]');
const method = (page) => page.locator('select[name="blq_method"]');

test("require_explicit_settings leaves the BLQ method to be chosen, and Calculate waits for it", async ({ page }) => {
  // The unit labels are required too (opnca-r#56), so this session declares them and the test
  // stays about the BLQ method; launcher-units.spec.js covers the labels.
  const s = await serve('require_explicit_settings = TRUE, mapping = list(units = list(concentration = "ng/mL", time = "h", dose = "mg"))');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();

  await expect(method(page)).toHaveValue("");
  await expect(method(page).locator("option").first()).toHaveText(/choose/);
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText("BLQ method and rules");
  await expect(page.locator("#an-blocked")).toContainText("blq_method");

  // The server refuses too, whatever the page does, and says what is missing.
  const refused = await page.evaluate(async () => {
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/calculate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE",
        blq_predose: "zero", blq_postdose: "exclude", blq_terminal: "exclude",
        units: { concentration: "ng/mL", time: "h", dose: "mg" }
      })
    });
    const body = await r.json();
    return { status: r.status, code: body.error.code, message: body.error.message };
  });
  expect(refused.status).toBe(400);
  expect(refused.code).toBe("SETTINGS_REQUIRED");
  expect(refused.message).toContain("blq_method");

  await rule(page, "blq_predose").selectOption("zero");
  await rule(page, "blq_postdose").selectOption("exclude");
  await rule(page, "blq_terminal").selectOption("exclude");
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText("blq_method");
  await method(page).selectOption("conventional");
  await expect(page.locator("#codegen-preview")).toBeEnabled();

  // Even the default is stated, so nothing is left to a default.
  const code = await page.locator("#codegen-output").textContent();
  expect(code).toContain('model = blq_model("conventional")');
  for (const name of RULES) expect(code).toContain(name + " = ");

  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
});

test("a preset blq_method fills the select, so Calculate only waits for what the preset left out", async ({ page }) => {
  const s = await serve('require_explicit_settings = TRUE, mapping = list(blq_method = "censored_lognormal", blq_predose = "zero")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await expect(method(page)).toHaveValue("censored_lognormal");
  await expect(rule(page, "blq_predose")).toHaveValue("zero");
  await expect(rule(page, "blq_postdose")).toHaveValue("");
  await expect(page.locator("#an-blocked")).toContainText("blq_postdose, blq_terminal");
  await expect(page.locator("#an-blocked")).not.toContainText("blq_method");
  // require_explicit_settings requires the unit labels as well, and none was declared
  await expect(page.locator("#an-blocked")).toContainText("unit labels");
});

test("require_blq_rules alone leaves the BLQ method select as it was", async ({ page }) => {
  const s = await serve("require_blq_rules = TRUE");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await expect(method(page)).toHaveValue("conventional");
  await expect(method(page).locator('option[value=""]')).toHaveCount(0);
  await expect(page.locator("#an-blocked")).toContainText("BLQ rules");
  await expect(page.locator("#an-blocked")).not.toContainText("blq_method");
});

test("the outlier screening waits for the BLQ rules and runs with the ones chosen on Analyze", async ({ page }) => {
  const s = await serve('require_blq_rules = TRUE, mapping = list(lloq = "LLOQ", blq = "QFLAG")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);

  await nav(page, "outliers");
  await expect(page.locator("#outliers-blq-note")).toBeVisible();
  await expect(page.locator("#outliers-blq-note")).toContainText("blq_predose, blq_postdose, blq_terminal");
  let posted = 0;
  page.on("request", (r) => { if (/api\/v1\/(analysis\/outliers|jobs)/.test(r.url()) && r.method() === "POST") posted++; });
  await page.locator("#outliers-run").click();
  await expect(page.locator("#status")).toContainText("Choose the BLQ rules");
  expect(posted).toBe(0);

  // The server refuses too.
  const refused = await page.evaluate(async () => {
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/outliers"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE" })
    });
    return { status: r.status, code: (await r.json()).error.code };
  });
  expect(refused).toEqual({ status: 400, code: "BLQ_RULES_REQUIRED" });

  await nav(page, "codegen");
  await rule(page, "blq_predose").selectOption("half-lloq");
  await rule(page, "blq_postdose").selectOption("zero");
  await rule(page, "blq_terminal").selectOption("exclude");

  await nav(page, "outliers");
  await expect(page.locator("#outliers-blq-note")).toBeHidden();
  // the code the view shows carries the rules the screening will use
  const outliersCode = page.locator("#outliers-code-output");
  await expect(outliersCode).toContainText('blq_predose = "half-lloq"');
  await expect(outliersCode).toContainText('blq_postdose = "zero"');
  await expect(outliersCode).toContainText('blq_terminal = "exclude"');

  const sent = page.waitForRequest((r) => /api\/v1\/(analysis\/outliers|jobs)/.test(r.url()) && r.method() === "POST");
  await page.locator("#outliers-run").click();
  const body = JSON.parse((await sent).postData());
  const rules = body.params || body;
  expect(rules.blq_predose).toBe("half-lloq");
  expect(rules.blq_postdose).toBe("zero");
  expect(rules.blq_terminal).toBe("exclude");
});

test("without the requirement the outlier screening has no BLQ note and sends no rules", async ({ page }) => {
  const s = await serve("");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "outliers");
  await expect(page.locator("#outliers-blq-note")).toBeHidden();
  await expect(page.locator("#outliers-code-output")).toContainText("screen_outliers(");
  await expect(page.locator("#outliers-code-output")).not.toContainText("blq_predose");
});

const ROLES = ["id", "time", "concentration", "dose", "route", "lloq", "blq", "nominal_time"];
const mapped = (page, role) => page.locator('[data-mapping-role="' + role + '"]');

test("guess_roles = FALSE starts every role empty, and says nothing was guessed", async ({ page }) => {
  const s = await serve("guess_roles = FALSE");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await page.locator("#mapping-more > summary").click();
  for (const role of ROLES) {
    await expect(mapped(page, role)).toHaveValue("");
  }
  await expect(page.locator("#mapping-source-note")).toContainText("does not guess columns");
  await expect(page.locator("#mapping-source-note")).not.toContainText("Guessed from column names");
  // the required roles are flagged as needing a choice
  await expect(mapped(page, "id")).toHaveClass(/needs-attention/);

  // a choice still works and is what the analysis uses
  await mapped(page, "id").selectOption("USUBJID");
  await expect(mapped(page, "id")).toHaveValue("USUBJID");
});

test("guess_roles = FALSE still takes what the preset mapping gives", async ({ page }) => {
  const s = await serve('guess_roles = FALSE, mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", lloq = "LLOQ", blq = "QFLAG")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await page.locator("#mapping-more > summary").click();
  await expect(mapped(page, "id")).toHaveValue("USUBJID");
  await expect(mapped(page, "time")).toHaveValue("ACTUAL_TIME");
  await expect(mapped(page, "concentration")).toHaveValue("CONC");
  await expect(mapped(page, "lloq")).toHaveValue("LLOQ");
  await expect(mapped(page, "blq")).toHaveValue("QFLAG");
  // not in the preset: not guessed, although DOSE and ROUTE are in the data under those names
  await expect(mapped(page, "dose")).toHaveValue("");
  await expect(mapped(page, "route")).toHaveValue("");
  await expect(page.locator("#mapping-source-note")).toContainText("Set by the launcher");
});

test("by default the roles are still guessed from the column names", async ({ page }) => {
  const s = await serve("");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await expect(mapped(page, "id")).toHaveValue("USUBJID");
  await expect(mapped(page, "time")).toHaveValue("ACTUAL_TIME");
  await expect(page.locator("#mapping-source-note")).toContainText("Guessed from column names");
});
