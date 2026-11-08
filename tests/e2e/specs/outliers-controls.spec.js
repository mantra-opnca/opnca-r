// The Outliers controls (opnca-r#55): the checks as a labelled list, an explicit On/Off for
// every statistical rule, "Compare within" a grouping view, field-level validation, distinct
// counts, and use by keyboard and on a narrow screen. The request body and the generated R
// code must say exactly what the controls show.
const { test, expect } = require("@playwright/test");
const path = require("path");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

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

const ASCENDING = path.join(__dirname, "..", "..", "..", "inst", "extdata", "ascending_dose_sample.csv");
const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();
const openDetails = (page, selector) => page.locator(selector).evaluate((d) => { d.open = true; });
const RULES = ["zscore", "mad", "iqr", "dixon_alpha", "grubbs_alpha", "max_curvature"];

async function open(page, demo) {
  const response = await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/" + (demo || "cohort_sample.csv"), { data: {} });
  expect(response.ok()).toBeTruthy();
  const monitor = attachMonitor(page);
  await page.goto(baseUrl);
  await expect(page.locator("#preview-card")).toBeVisible();
  return monitor;
}

async function healthy(page, monitor, label) {
  await settle(page);
  const { problems } = await checkInvariants(page, monitor);
  expect(problems, label).toEqual([]);
}

async function openRules(page) {
  await openDetails(page, "#panel-outliers details.tool-settings:has(> summary:text('Settings'))");
  await openDetails(page, "#panel-outliers details.an-group:has(> summary:text('Observation and parameter checks'))");
}

// Submit and return the params of the job it starts.
async function submitAndCapture(page) {
  const started = page.waitForRequest((r) => r.method() === "POST" && /\/api\/v1\/jobs$/.test(r.url()) && (r.postData() || "").includes("run_observation"));
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  return JSON.parse((await started).postData()).params;
}

async function uploadAscending(page) {
  await nav(page, "data");
  await page.locator("#upload-input").setInputFiles(ASCENDING);
  await expect(page.locator("#dataset-label")).toContainText("360 rows");
  await settle(page);
}

test("outliers: the checks are a labelled list with the flagging checks apart from the informational ones", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "outliers");
  await expect(page.getByText("Checks to run", { exact: true })).toBeVisible();
  const names = await page.locator("#ol-checks .check-name").allTextContents();
  expect(names).toEqual([
    "Unusual points", "Unusual profile shapes", "Extreme parameters",
    "Leave-one-time-out influence", "Cohort influence"
  ]);
  // No name starts with a level number (the old "1 Points, 2 Profiles" chips).
  names.forEach((n) => expect(n).not.toMatch(/^\d/));
  // Each row explains itself and says what it can do, with the level only as secondary text.
  await expect(page.locator("#ol-checks .check-desc")).toHaveCount(5);
  await expect(page.locator("#ol-checks .check-meta").first()).toContainText("Level 1");
  const groups = await page.locator("#ol-checks .check-group-title").allTextContents();
  expect(groups[0]).toContain("Flagging checks");
  expect(groups[1]).toContain("Informational analyses");
  await expect(page.locator("#ol-checks .check-row").nth(3)).toContainText("never flag or exclude").catch(async () => {
    await expect(page.locator("#ol-checks")).toContainText("never flag or exclude anything");
  });
  await healthy(page, monitor, "outliers checks list");
});

test("outliers: every rule has an On/Off switch; Off is the NULL rule in the request and the code, and On restores the value", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "outliers");
  await openRules(page);
  for (const key of RULES) {
    const group = page.locator('[data-opt-number="' + key + '"]');
    await expect(group.locator("[data-opt-switch]")).toBeChecked();
    await expect(group.locator("[data-opt-input]")).toBeVisible();
  }
  const code = page.locator("#outliers-code-output");
  await expect(code).not.toContainText("point_outlier_rules");   // the defaults are not spelled out

  // Off: the threshold goes away, the code says NULL, and nothing huge stands in for it.
  const z = page.locator('[data-opt-number="zscore"]');
  await z.locator("[data-opt-input]").fill("2.5");
  await z.locator("[data-opt-switch]").uncheck();
  await expect(z.locator("[data-opt-input]")).toBeHidden();
  await expect(z.locator(".opt-state")).toHaveText("Off");
  await expect(code).toContainText("zscore = NULL");
  const off = await submitAndCapture(page);
  expect(off.zscore).toBe("");
  for (const key of ["mad", "iqr", "dixon_alpha", "grubbs_alpha", "max_curvature"]) {
    expect(typeof off[key]).toBe("number");
    expect(off[key]).toBeLessThan(1000);
  }
  await expect(page.locator("#outliers-result")).toBeVisible({ timeout: 120000 });
  await healthy(page, monitor, "a rule off");

  // On again: the value that was typed before is back, and the code uses it.
  await z.locator("[data-opt-switch]").check();
  await expect(z.locator("[data-opt-input]")).toBeVisible();
  await expect(z.locator("[data-opt-input]")).toHaveValue("2.5");
  await expect(code).toContainText("zscore = 2.5");
  await expect(code).not.toContainText("zscore = NULL");

  // The bend check says it is within-profile.
  await expect(page.locator("#help-max_curvature")).toContainText("Not a comparison with other profiles");
  await expect(page.locator("#help-max_curvature")).toContainText("does not change it");
  await healthy(page, monitor, "a rule back on");
});

test("outliers: Compare within offers the Data view's grouping views, sends group_by and shows the groups on the result", async ({ page }) => {
  const monitor = await open(page);
  await uploadAscending(page);
  await nav(page, "outliers");
  const select = page.locator("#ol-compare-within");
  const labels = await select.locator("option").allTextContents();
  expect(labels[0]).toContain("None");
  expect(labels).toContain("Dose");
  await expect(select).toHaveValue("none");   // pooled is the default
  await expect(page.locator("#outliers-code-output")).not.toContainText("group_by");

  await select.selectOption({ label: "Dose" });
  await expect(page.locator("#outliers-code-output")).toContainText('group_by = "DOSE"');
  const params = await submitAndCapture(page);
  expect(params.group_by).toEqual(["DOSE"]);
  await expect(page.locator("#outliers-result")).toBeVisible({ timeout: 120000 });
  await expect(page.locator("#panel-outliers button.busy")).toHaveCount(0, { timeout: 120000 });
  await settle(page);

  // The result says what was compared, with the group sizes, and that flags are not exclusions.
  const context = page.locator("#ol-context");
  await expect(context).toContainText("Compared within Dose: 5 groups");
  await expect(context).toContainText("DOSE=10, 6 profiles");
  await expect(context).toContainText("Flags are not exclusions");
  await expect(context).toContainText("does not change it");   // the bend check, not changed by grouping
  await expect(page.locator("#outliers-tables [role=tab]", { hasText: "Groups" })).toBeVisible();
  // Headline counts are distinct points/profiles and say what they count.
  await expect(page.locator("#ol-sub-1")).toContainText("rule hit");
  await healthy(page, monitor, "grouped outliers result");

  // Back to None: pooled again, no Groups tab, and the context says so.
  await select.selectOption("none");
  await expect(page.locator("#outliers-code-output")).not.toContainText("group_by");
  const pooled = await submitAndCapture(page);
  expect(pooled.group_by).toBeUndefined();
  await expect(page.locator("#panel-outliers button.busy")).toHaveCount(0, { timeout: 120000 });
  await settle(page);
  await expect(page.locator("#ol-context")).toContainText("all profiles together");
  await expect(page.locator("#outliers-tables [role=tab]", { hasText: "Groups" })).toHaveCount(0);
  await healthy(page, monitor, "pooled again");
});

test("outliers: a grouping the data cannot support stays listed but unavailable, with the reason", async ({ page }) => {
  const monitor = await open(page);
  const fs = require("fs");
  const lines = fs.readFileSync(ASCENDING, "utf8").trim().split("\n");
  // Give one profile two different doses: Dose cannot define a group.
  const i = lines.findIndex((l, k) => k > 0 && l.startsWith("SAD-101,0.25,"));
  lines[i] = lines[i].replace(",10,", ",99,");
  await nav(page, "data");
  await page.locator("#upload-input").setInputFiles({ name: "varying-dose.csv", mimeType: "text/csv", buffer: Buffer.from(lines.join("\n") + "\n", "utf8") });
  await expect(page.locator("#dataset-label")).toContainText("360 rows");
  await settle(page);
  await nav(page, "outliers");
  const dose = page.locator("#ol-compare-within option", { hasText: "Dose" });
  await expect(dose).toBeDisabled();
  await expect(dose).toContainText("unavailable");
  await expect(page.locator("#ol-compare-help")).toContainText("Unavailable");
  await healthy(page, monitor, "unavailable grouping");
});

test("outliers: an invalid setting is marked at the field and summarised, nothing is sent, and what was typed is kept", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "outliers");
  await openRules(page);
  let jobs = 0;
  page.on("request", (r) => { if (r.method() === "POST" && /\/api\/v1\/jobs$/.test(r.url())) { jobs += 1; } });

  const mad = page.locator('[data-opt-number="mad"] [data-opt-input]');
  await mad.fill("");
  const alpha = page.locator('[data-opt-number="dixon_alpha"] [data-opt-input]');
  await alpha.fill("1.5");
  await page.getByRole("button", { name: "Screen for outliers" }).click();

  const summary = page.locator("#outliers-form [data-error-summary]");
  await expect(summary).toBeVisible();
  await expect(summary).toContainText("2 settings need attention");
  await expect(summary).toContainText("Median-based (MAD)");
  await expect(summary).toContainText("Dixon's Q test");
  await expect(mad).toHaveAttribute("aria-invalid", "true");
  await expect(alpha).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator("#outliers-form .field-error")).toHaveCount(2);
  expect(jobs).toBe(0);
  // What was typed is still there; the first problem has focus.
  await expect(mad).toHaveValue("");
  await expect(alpha).toHaveValue("1.5");
  await expect(mad).toBeFocused();
  await healthy(page, monitor, "invalid settings shown");

  // Fixing a field clears its own error as soon as it is edited.
  await alpha.fill("0.05");
  await expect(alpha).not.toHaveAttribute("aria-invalid", "true");
  await expect(summary).toContainText("1 setting needs attention");
  await mad.fill("3");
  await expect(summary).toBeHidden();

  // Every check off: it says so instead of running nothing.
  for (const name of ["run_observation", "run_trajectory", "run_metric", "loto_sensitivity", "bias_sensitivity"]) {
    await page.locator('#outliers-form input[name="' + name + '"]').uncheck();
  }
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(summary).toContainText("Turn on at least one check");
  expect(jobs).toBe(0);
  await healthy(page, monitor, "no check on");
});

test("outliers: the rule switches work from the keyboard", async ({ page }) => {
  await open(page);
  await nav(page, "outliers");
  await openRules(page);
  const sw = page.locator('[data-opt-number="iqr"] [data-opt-switch]');
  await sw.focus();
  await expect(sw).toBeFocused();
  await page.keyboard.press("Space");
  await expect(sw).not.toBeChecked();
  await expect(page.locator('[data-opt-number="iqr"] [data-opt-input]')).toBeHidden();
  await expect(page.locator("#outliers-code-output")).toContainText("iqr = NULL");
  await page.keyboard.press("Space");
  await expect(sw).toBeChecked();
  await expect(page.locator('[data-opt-number="iqr"] [data-opt-input]')).toBeVisible();
});

test("outliers: the setup and result fit a phone-sized screen", async ({ page }) => {
  const monitor = await open(page);
  await page.setViewportSize({ width: 390, height: 800 });
  await nav(page, "outliers");
  await openRules(page);
  await expect(page.locator("#ol-checks")).toBeVisible();
  const overflow = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(overflow).toBeLessThanOrEqual(0);
  // A switch and its checkbox are large enough to hit with a finger.
  const box = await page.locator('[data-opt-number="zscore"] .opt-switch').boundingBox();
  expect(box.height).toBeGreaterThanOrEqual(34);
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(page.locator("#outliers-result")).toBeVisible({ timeout: 120000 });
  await expect(page.locator("#panel-outliers button.busy")).toHaveCount(0, { timeout: 120000 });
  await settle(page);
  const after = await page.evaluate(() => document.documentElement.scrollWidth - window.innerWidth);
  expect(after).toBeLessThanOrEqual(0);
  await healthy(page, monitor, "outliers on a phone");
});
