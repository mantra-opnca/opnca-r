// Exclusions made before the session (the preset's `excluded` role) stay when
// the analyst excludes a point in the app (opnca-r#49).
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const PRELUDE = [
  'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
  // One row of the first subject was excluded, with a reason, before the session.
  "d$NCA_EXCLUDED <- seq_len(nrow(d)) == 3",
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
      'mapping = list(id = "USUBJID", time = "ACTUAL_TIME", concentration = "CONC", dose = "DOSE", route = "ROUTE", excluded = "NCA_EXCLUDED")'
    ].join(", ")
  });
});

test.afterAll(async () => {
  expect(await stopServe(server)).toBe(0);
});

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();
const openDetails = (page, selector) => page.locator(selector).evaluate((d) => { d.open = true; });

test("an in-app exclusion adds to the preset's, and Restore all leaves the preset's", async ({ page }) => {
  await page.goto(server.url);
  await expect(page.locator('[data-mapping-role="excluded"]')).toHaveValue("NCA_EXCLUDED");

  await nav(page, "profiles");
  await page.locator(".pv-thumb[data-id]:not([data-id=''])").nth(1).click();
  await openDetails(page, "details:has(> summary:text-is('Points'))");
  await page.locator("#pv-points tbody tr").nth(2).getByRole("button", { name: /^Exclude/ }).click();

  // The ledger lists both, by source, and the preset's row has no Restore button.
  await openDetails(page, "#pv-exclusions");
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (2)");
  const body = page.locator("#pv-exclusions-body");
  await expect(body).toContainText("1 manual");
  await expect(body).toContainText("1 mapping");
  await expect(body).toContainText("set before the session");
  await expect(body.getByRole("button", { name: /^Restore (?!all)/ })).toHaveCount(1);
  await expect(body.locator("pre")).toContainText('as.logical(df[["NCA_EXCLUDED"]])');

  // The analysis reads the union.
  await nav(page, "data");
  await expect(page.locator('[data-mapping-role="excluded"]')).toHaveValue("OPNCA_EXCLUDED");
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await page.locator("#rs-tab-profiles").click();
  await expect(page.locator("#rs-profile-note")).toContainText("2 excluded observations");

  // Restore all clears the app's own columns; the preset's column is the mapping again.
  await nav(page, "profiles");
  await openDetails(page, "#pv-exclusions");
  await page.getByRole("button", { name: "Restore all" }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (0)");
  await nav(page, "data");
  await expect(page.locator('[data-mapping-role="excluded"]')).toHaveValue("NCA_EXCLUDED");
});
