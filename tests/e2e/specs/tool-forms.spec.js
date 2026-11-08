// FIM, Morphometry and Dose proportionality on the shared form controls (opnca-r#55):
// settings that apply only to one choice, help and units at the field, relationships between
// fields stated and checked together, and an error summary that leaves what was typed alone.
const { test, expect } = require("@playwright/test");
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

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();
const openDetails = (page, selector) => page.locator(selector).evaluate((d) => { d.open = true; });

async function open(page) {
  const response = await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/cohort_sample.csv", { data: {} });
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

function countPosts(page, pattern) {
  const box = { n: 0 };
  page.on("request", (r) => { if (r.method() === "POST" && pattern.test(r.url())) { box.n += 1; } });
  return box;
}

test("fim: the sigma fields follow the error model and the others are marked inactive", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "fim");
  await openDetails(page, "#panel-fim details.tool-settings:has(> summary:text('Settings'))");
  await openDetails(page, "#fim-form details.an-group:has(> summary:text('Residual error model'))");
  const field = (name) => page.locator('#fim-form .cond-field:has(input[name="' + name + '"])');
  const input = (name) => page.locator('#fim-form input[name="' + name + '"]');

  // lognormal (the default): only the lognormal SD applies.
  await expect(input("sigma")).toBeEnabled();
  await expect(input("sigma_add")).toBeDisabled();
  await expect(input("sigma_prop")).toBeDisabled();
  await expect(field("sigma_add")).toHaveClass(/is-inactive/);
  await expect(field("sigma_add")).toContainText("Used only with the additive and combined models");

  await page.locator('#fim-form select[name="error_model"]').selectOption("additive");
  await expect(input("sigma")).toBeDisabled();
  await expect(input("sigma_add")).toBeEnabled();
  await expect(input("sigma_prop")).toBeDisabled();

  await page.locator('#fim-form select[name="error_model"]').selectOption("proportional");
  await expect(input("sigma_add")).toBeDisabled();
  await expect(input("sigma_prop")).toBeEnabled();

  await page.locator('#fim-form select[name="error_model"]').selectOption("combined");
  await expect(input("sigma")).toBeDisabled();
  await expect(input("sigma_add")).toBeEnabled();
  await expect(input("sigma_prop")).toBeEnabled();
  await expect(field("sigma")).toContainText("Used only with the lognormal model");

  // An inactive value never reaches the code: the lognormal SD is not turned into 0.
  await page.locator('#fim-form select[name="error_model"]').selectOption("additive");
  await input("sigma_add").fill("0.5");
  const code = page.locator("#fim-code-output");
  await expect(code).toContainText('error_model = "additive"');
  await expect(code).toContainText("sigma_add = 0.5");
  await expect(code).not.toContainText("sigma = ");
  await healthy(page, monitor, "fim error model");
});

test("fim: an empty setting is marked, nothing runs, and what was typed stays", async ({ page }) => {
  const monitor = await open(page);
  const posts = countPosts(page, /\/api\/v1\/jobs$/);
  await nav(page, "fim");
  await openDetails(page, "#panel-fim details.tool-settings:has(> summary:text('Settings'))");
  await openDetails(page, "#fim-form details.an-group:has(> summary:text('Candidate search'))");
  const iterations = page.locator('#fim-form input[name="max_iterations"]');
  await iterations.fill("");
  await page.locator("#fim-run").click();
  const summary = page.locator("#fim-form [data-error-summary]");
  await expect(summary).toBeVisible();
  await expect(summary).toContainText("1 setting needs attention");
  await expect(iterations).toHaveAttribute("aria-invalid", "true");
  await expect(iterations).toBeFocused();
  expect(posts.n).toBe(0);
  await expect(iterations).toHaveValue("");
  await healthy(page, monitor, "fim invalid");
  await iterations.fill("30");
  await expect(summary).toBeHidden();
});

test("morphometry: each assay and prior value says what it is at the field, and an empty one is refused", async ({ page }) => {
  const monitor = await open(page);
  const posts = countPosts(page, /\/api\/v1\/analysis\/morphometry$/);
  await nav(page, "morphometry");
  await openDetails(page, "#panel-morphometry details.tool-settings:has(> summary:text('Settings'))");
  await page.locator("#morphometry-form details.an-group").first().evaluate((d) => { d.open = true; });   // Assay & smoothing prior
  // Every value is described by help text that is part of the page (not a hover tooltip).
  const names = ["assay_cv", "blq_penalty_weight", "base_smoothing_penalty", "prior_smoothing_scale", "correlation_length_scale"];
  for (const name of names) {
    const el = page.locator('#morphometry-form input[name="' + name + '"]');
    const id = await el.getAttribute("aria-describedby");
    expect(id, name).toBeTruthy();
    await expect(page.locator("#" + id)).toBeVisible();
    expect((await page.locator("#" + id).textContent()).length).toBeGreaterThan(30);
  }
  await expect(page.locator("#mo-help-assay")).toContainText("0.10 is 10%");
  await expect(page.locator('#morphometry-form label:has(input[name="assay_cv"])')).toContainText("fraction");

  await page.locator('#morphometry-form input[name="assay_cv"]').fill("");
  await page.locator("#morphometry-run").click();
  await expect(page.locator("#morphometry-form [data-error-summary]")).toContainText("Assay CV");
  await expect(page.locator('#morphometry-form input[name="assay_cv"]')).toHaveAttribute("aria-invalid", "true");
  expect(posts.n).toBe(0);
  await healthy(page, monitor, "morphometry invalid");
});

test("dose proportionality: the limits and alpha are explained together and checked together", async ({ page }) => {
  const monitor = await open(page);
  const posts = countPosts(page, /\/api\/v1\/analysis\/dose-proportionality$/);
  await nav(page, "dose-proportionality");
  await openDetails(page, "#panel-dose-proportionality details.tool-settings:has(> summary:text('Settings'))");
  await openDetails(page, "#dp-form details.an-group:has(> summary:text('Liberal criterion'))");
  const strict = page.locator("#dp-help-strict");
  await expect(strict).toContainText("90% confidence interval");
  await expect(strict).toContainText("0.8 to 1.25");
  // The sentence follows the fields.
  await page.locator('#dp-form input[name="alpha"]').fill("0.1");
  await expect(strict).toContainText("80% confidence interval");
  await page.locator('#dp-form input[name="alpha"]').fill("0.05");

  // Several related mistakes at once: one summary, each marked at its own field.
  await page.locator('#dp-form input[name="alpha"]').fill("0.7");
  await page.locator('#dp-form input[name="upper_limit"]').fill("0.5");
  await page.locator('#dp-form input[name="liberal_lower_limit"]').fill("0.9");
  await page.locator("#dp-run").click();
  const summary = page.locator("#dp-form [data-error-summary]");
  await expect(summary).toBeVisible();
  await expect(summary).toContainText("Alpha must be above 0 and below 0.5");
  await expect(summary).toContainText("The upper limit must be above the lower limit");
  await expect(summary).toContainText("liberal criterion is the wider one");
  await expect(page.locator('#dp-form input[name="alpha"]')).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator('#dp-form input[name="upper_limit"]')).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator('#dp-form input[name="liberal_lower_limit"]')).toHaveAttribute("aria-invalid", "true");
  expect(posts.n).toBe(0);
  // What was typed is still there.
  await expect(page.locator('#dp-form input[name="alpha"]')).toHaveValue("0.7");
  await healthy(page, monitor, "dose proportionality invalid");

  // A blank limit is an error now, not silently the default.
  await page.locator('#dp-form input[name="alpha"]').fill("0.05");
  await page.locator('#dp-form input[name="upper_limit"]').fill("1.25");
  await page.locator('#dp-form input[name="liberal_lower_limit"]').fill("0.5");
  await page.locator('#dp-form input[name="lower_limit"]').fill("");
  await page.locator("#dp-run").click();
  await expect(summary).toContainText("Lower limit");
  expect(posts.n).toBe(0);
});
