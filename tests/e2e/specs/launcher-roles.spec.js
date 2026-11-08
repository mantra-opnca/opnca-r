// A launcher-managed session never guesses a column role (opnca-r#57): the server refuses a
// request that omits one (ROLE_REQUIRED), the Bioequivalence view leaves period, treatment,
// sequence and subject unselected, and the dose proportionality view starts on "choose the column".
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

const BE_PRELUDE = [
  'path <- file.path(tempdir(), "be.csv")',
  'file.copy(system.file("extdata", "be_2x2_sample.csv", package = "opnca"), path)'
].join("\n");
const DP_PRELUDE = [
  'path <- file.path(tempdir(), "dp.csv")',
  'file.copy(system.file("extdata", "dose_proportionality_sample.csv", package = "opnca"), path)'
].join("\n");

const servers = [];
async function serve(prelude, args) {
  const s = await startServe({ prelude, args: "data_path = path" + (args ? ", " + args : "") });
  servers.push(s);
  return s;
}
test.afterAll(async () => {
  for (const s of servers) await stopServe(s);
});

const NCA_ROLES = 'id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE"';
const beSelect = (page, name) => page.locator('#be-form select[name="' + name + '"]');

test("under guess_roles = FALSE the Bioequivalence view opens with nothing chosen and cannot run until it is", async ({ page }) => {
  const s = await serve(BE_PRELUDE, "guess_roles = FALSE, mapping = list(" + NCA_ROLES + ")");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/be\.csv/);
  await nav(page, "bioequivalence");

  for (const role of ["period", "treatment", "sequence", "subject"]) {
    await expect(beSelect(page, role)).toHaveValue("");
  }
  await expect(page.locator("#be-layout")).toContainText("Choose the subject, period and treatment columns");

  // Running names the two required columns and sends nothing.
  let sent = 0;
  page.on("request", (req) => { if (/analysis\/bioequivalence$/.test(req.url()) && req.method() === "POST") sent += 1; });
  await page.locator("#be-run").click();
  await expect(page.locator("#be-form .form-error-summary, #be-form [role=alert]").first()).toBeVisible();
  await expect(page.locator("#be-form")).toContainText("Period");
  await expect(page.locator("#be-form")).toContainText("Treatment");
  expect(sent).toBe(0);

  // The server refuses the same request whatever the page does, and names the role.
  const refused = await page.evaluate(async () => {
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/bioequivalence"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE", period: "PERIOD", treatment: "TREATMENT" })
    });
    const body = await r.json();
    return { status: r.status, code: body.error.code, message: body.error.message };
  });
  expect(refused.status).toBe(400);
  expect(refused.code).toBe("ROLE_REQUIRED");
  expect(refused.message).toContain("Not set: id.");

  // Choosing them is enough to read the design and run.
  await beSelect(page, "period").selectOption("PERIOD");
  await beSelect(page, "treatment").selectOption("TREATMENT");
  await expect(page.locator("#be-layout")).toContainText("6 subjects");
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible({ timeout: 30000 });
  // the refused request above, and this run
  expect(sent).toBe(2);
});

test("a preset names period, treatment and sequence, so the view opens with them under guess_roles = FALSE", async ({ page }) => {
  const s = await serve(BE_PRELUDE, 'guess_roles = FALSE, mapping = list(' + NCA_ROLES + ', period = "PERIOD", treatment = "TREATMENT")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/be\.csv/);
  await nav(page, "bioequivalence");
  await expect(beSelect(page, "period")).toHaveValue("PERIOD");
  await expect(beSelect(page, "treatment")).toHaveValue("TREATMENT");
  // not in the preset: not guessed, although a SEQUENCE-like name would have been
  await expect(beSelect(page, "sequence")).toHaveValue("");
  await expect(beSelect(page, "subject")).toHaveValue("");
  await expect(page.locator("#be-layout")).toContainText("6 subjects");
});

test("by default the Bioequivalence view still preselects the design columns it recognises", async ({ page }) => {
  const s = await serve(BE_PRELUDE, "");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/be\.csv/);
  await nav(page, "bioequivalence");
  await expect(beSelect(page, "period")).toHaveValue("PERIOD");
  await expect(beSelect(page, "treatment")).toHaveValue("TREATMENT");
  await expect(page.locator("#be-layout")).toContainText("6 subjects");
});

test("under guess_roles = FALSE the dose proportionality view starts on the choose-a-column option", async ({ page }) => {
  const s = await serve(DP_PRELUDE, "guess_roles = FALSE");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/dp\.csv/);
  await nav(page, "dose-proportionality");
  for (const name of ["subject", "dose", "exposure"]) {
    await expect(page.locator('#dp-form select[name="' + name + '"]')).toHaveValue("");
  }
  const refused = await page.evaluate(async () => {
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/dose-proportionality"), {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ dose: "DOSE" })
    });
    const body = await r.json();
    return { status: r.status, code: body.error.code, message: body.error.message };
  });
  expect(refused.status).toBe(400);
  expect(refused.code).toBe("ROLE_REQUIRED");
  expect(refused.message).toContain("subject, metric_value");
});

test("by default the dose proportionality view still guesses its columns", async ({ page }) => {
  const s = await serve(DP_PRELUDE, "");
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/dp\.csv/);
  await nav(page, "dose-proportionality");
  await expect(page.locator('#dp-form select[name="subject"]')).toHaveValue("SUBJECT_ID");
  await expect(page.locator('#dp-form select[name="exposure"]')).toHaveValue("METRIC_VALUE");
});
