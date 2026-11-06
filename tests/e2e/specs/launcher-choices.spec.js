// A launcher session never picks what changes the science (opnca-r#42): BLQ rules
// that must be chosen, a preset blq_method, no nominal time read as actual time, and
// guessed roles that say so.
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

const COHORT = [
  'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
  "d$LLOQ <- 3",
  "d$QFLAG <- d$CONC < 3"
];
const prelude = (...extra) => COHORT.concat(extra, [
  'path <- file.path(tempdir(), "analysis.csv")',
  "write.csv(d, path, row.names = FALSE)"
]).join("\n");

const servers = [];
async function serve(args, ...extra) {
  const s = await startServe({ prelude: prelude(...extra), args: "data_path = path" + (args ? ", " + args : "") });
  servers.push(s);
  return s;
}
test.afterAll(async () => {
  for (const s of servers) await stopServe(s);
});

const RULES = ["blq_predose", "blq_postdose", "blq_terminal"];
const rule = (page, name) => page.locator('select[name="' + name + '"]');

test("with require_blq_rules the three rules start empty and Calculate waits for all of them", async ({ page }) => {
  const s = await serve('require_blq_rules = TRUE, mapping = list(lloq = "LLOQ", blq = "QFLAG")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();

  await expect(page.locator("#an-blq-rules")).toBeVisible();
  await expect(page.locator("#an-blq-rules-why")).toContainText("this session needs you to choose them");
  for (const name of RULES) {
    await expect(rule(page, name)).toHaveValue("");
    await expect(rule(page, name).locator("option").first()).toHaveText(/choose/);
  }
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText("blq_predose, blq_postdose, blq_terminal");

  // The server refuses too, whatever the page does.
  const refused = await page.evaluate(async () => {
    const r = await fetch(window.opncaApi.url("/api/v1/analysis/calculate"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE" })
    });
    return { status: r.status, code: (await r.json()).error.code };
  });
  expect(refused).toEqual({ status: 400, code: "BLQ_RULES_REQUIRED" });

  await rule(page, "blq_predose").selectOption("zero");
  await rule(page, "blq_postdose").selectOption("exclude");
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toContainText("blq_terminal");
  await rule(page, "blq_terminal").selectOption("exclude");
  await expect(page.locator("#codegen-preview")).toBeEnabled();

  // The code states all three, at their values.
  const code = await page.locator("#codegen-output").textContent();
  for (const [name, value] of [["blq_predose", "zero"], ["blq_postdose", "exclude"], ["blq_terminal", "exclude"]]) {
    expect(code).toContain(name + ' = "' + value + '"');
  }
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
});

test("the rules are required even when no BLQ column is mapped, and a preset fills them with blq_method", async ({ page }) => {
  const s = await serve(
    'require_blq_rules = TRUE, mapping = list(blq_method = "censored_lognormal", blq_predose = "half-lloq", ' +
      'blq_postdose = "zero", blq_terminal = "lloq-over-sqrt2")'
  );
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  // Nothing BLQ is mapped, but the rules are still on the form because the session requires them.
  await expect(page.locator("#an-blq-rules")).toBeVisible();
  await expect(rule(page, "blq_predose")).toHaveValue("half-lloq");
  await expect(rule(page, "blq_postdose")).toHaveValue("zero");
  await expect(rule(page, "blq_terminal")).toHaveValue("lloq-over-sqrt2");
  await expect(page.locator('select[name="blq_method"]')).toHaveValue("censored_lognormal");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  const code = await page.locator("#codegen-output").textContent();
  expect(code).toContain('blq_predose = "half-lloq"');
  expect(code).toContain('model = blq_model("censored_lognormal")');
});

test("without the requirement the form keeps opnca()'s defaults", async ({ page }) => {
  const s = await serve('mapping = list(lloq = "LLOQ", blq = "QFLAG")');
  await page.goto(s.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await nav(page, "codegen");
  await expect(rule(page, "blq_predose")).toHaveValue("zero");
  await expect(rule(page, "blq_postdose")).toHaveValue("exclude");
  await expect(page.locator("#an-blq-rules-why")).toHaveText("(a BLQ flag or LLOQ column is mapped)");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
});

for (const column of ["NTIM", "NRRLT"]) {
  test("a dataset whose only time-like column is " + column + " gets no actual-time guess", async ({ page }) => {
    const s = await serve(
      "",
      "d[['" + column + "']] <- d$ACTUAL_TIME",
      "d$ACTUAL_TIME <- NULL"
    );
    await page.goto(s.url);
    await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
    // The time role is left unmapped (the select has no "none" entry, so read the mapping itself).
    expect(await page.evaluate(() => window.opncaMapping().time)).toBe("");
    await expect(page.locator('[data-mapping-role="time"]')).toHaveClass(/needs-attention/);
    await page.locator("#mapping-more > summary").click();
    // It is still available as the nominal time, for reference.
    await expect(page.locator('[data-mapping-role="nominal_time"]')).toHaveValue(column);
  });
}

test("a guessed role says it was guessed, and a guess is never remembered as a choice", async ({ page }) => {
  // A partial preset: the launcher sets the subject ID, the rest is guessed.
  const preset = await serve('mapping = list(id = "USUBJID")');
  await page.goto(preset.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  const note = page.locator("#mapping-source-note");
  await expect(note).toContainText("Set by the launcher's mapping: subject ID");
  await expect(note).toContainText("Guessed from column names (check them):");
  await expect(note.locator(".mapping-from-guess")).toContainText("time");
  await expect(note.locator(".mapping-from-guess")).not.toContainText("subject ID");

  // No preset: everything is a guess until the user chooses. After one choice and a
  // reload, only that role reads as remembered; the others are still guesses.
  const plain = await serve("");
  await page.goto(plain.url);
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await expect(page.locator(".mapping-from-guess")).toContainText("concentration");
  await page.locator('[data-mapping-role="concentration"]').selectOption("DOSE");
  await page.reload();
  await expect(page.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  await expect(page.locator(".mapping-from-saved")).toContainText("concentration");
  await expect(page.locator(".mapping-from-guess")).toContainText("time");
  await expect(page.locator(".mapping-from-guess")).not.toContainText("concentration");
  await expect(page.locator(".mapping-from-saved")).not.toContainText("time");
});
