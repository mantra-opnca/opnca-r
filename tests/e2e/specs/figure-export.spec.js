// Every chart can be exported where it is drawn, and every figure drawn this session
// is on the Export view's list (opnca-r#50).
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

test.describe.configure({ mode: "serial" });

let app;
test.beforeAll(async () => { app = await startApp(); });
test.afterAll(() => { stopApp(app.process); });

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

async function download(page, trigger) {
  const [file] = await Promise.all([page.waitForEvent("download"), trigger()]);
  const path = await file.path();
  const fs = require("fs");
  return { name: file.suggestedFilename(), text: fs.readFileSync(path, "utf8"), size: fs.statSync(path).size };
}

async function open(page) {
  const response = await page.request.post(app.url.replace(/\/$/, "") + "/api/v1/datasets/demo/cohort_sample.csv", { data: {} });
  expect(response.ok()).toBeTruthy();
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  return monitor;
}

async function healthy(page, monitor, label) {
  await settle(page);
  const { problems } = await checkInvariants(page, monitor);
  expect(problems, label).toEqual([]);
}

test("a Results chart has its own Export figure control, as PNG and SVG on white", async ({ page }) => {
  const monitor = await open(page);
  await page.locator("#rs-tab-profiles").click();
  const bar = page.locator("#rs-pane-profiles .fig-export-bar");
  await expect(bar.getByRole("button", { name: /^Export figure/ })).toBeVisible();

  const png = await download(page, () => bar.getByRole("button", { name: /^Export figure/ }).click());
  expect(png.name).toMatch(/^opnca-results-overlay-\d{8}\.png$/);
  expect(png.size).toBeGreaterThan(5000);

  await bar.getByLabel("Image format for this figure").selectOption("svg");
  const svg = await download(page, () => bar.getByRole("button", { name: /^Export figure/ }).click());
  expect(svg.name).toMatch(/\.svg$/);
  expect(svg.text).toContain("<svg");
  // The file is dark-on-white whatever the app theme.
  expect(svg.text).toMatch(/fill:\s*rgb\(255,\s*255,\s*255\)|fill="#ffffff"|rgb\(255, 255, 255\)/);

  // The boxplots are another figure on the same page.
  await page.locator("#rs-tab-boxplots").click();
  const boxes = await download(page, () => page.locator("#rs-pane-boxplots .fig-export-bar").getByRole("button", { name: /^Export figure/ }).click());
  expect(boxes.name).toMatch(/^opnca-results-boxplots-\d{8}\./);
  await healthy(page, monitor, "in-place export");
});

test("the Export view lists what has been drawn and exports it as drawn", async ({ page }) => {
  const monitor = await open(page);
  await page.locator("#rs-tab-profiles").click();
  await expect(page.locator("#rs-profile-chart .scatterlayer")).toBeVisible();
  await nav(page, "export");

  const drawn = page.locator('#ex-fig option[value="results-overlay"]');
  await expect(drawn).toHaveJSProperty("disabled", false);
  // Not drawn yet: listed, with where to draw it, but not selectable.
  const fim = page.locator('#ex-fig option[value="fim-cohort"]');
  await expect(fim).toHaveJSProperty("disabled", true);
  await expect(fim).toHaveText(/not drawn yet/);

  await page.locator("#ex-fig").selectOption("results-overlay");
  await expect(page.locator("#ex-fig-note")).toContainText("exported as it is drawn");
  const file = await download(page, () => page.locator("#ex-fig-go").click());
  expect(file.name).toMatch(/^opnca-results-overlay-\d{8}\.png$/);

  // Draw another chart and it appears without leaving the page open on Export.
  await nav(page, "outliers");
  await page.locator("#panel-outliers button[type=submit]").click();
  await expect(page.locator("#outliers-result")).toBeVisible({ timeout: 120000 });
  await nav(page, "export");
  await expect(page.locator('#ex-fig option[value="outliers-review"]')).toHaveJSProperty("disabled", false);
  await healthy(page, monitor, "export view lists drawn figures");
});

test("the mean concentration-time figure needs a time basis and then downloads", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "export");
  await page.locator("#ex-fig").selectOption("mean");
  await expect(page.locator("#ex-mean-controls")).toBeVisible();
  await expect(page.locator("#ex-mean-time-basis")).toHaveValue("");

  // Without a choice nothing is drawn or downloaded, and the page says why.
  await page.locator("#ex-fig-go").click();
  await expect(page.locator("#status")).toContainText("Choose the time");

  await page.locator("#ex-mean-time-basis").selectOption("actual");
  await page.locator("#ex-mean-statistic").selectOption("geometric");
  await page.locator("#ex-mean-error").selectOption("se");
  await page.locator("#ex-fig-scale").selectOption("log");
  await page.locator("#ex-fig-format").selectOption("svg");
  const file = await download(page, () => page.locator("#ex-fig-go").click());
  expect(file.name).toMatch(/^opnca-mean-log-\d{8}\.svg$/);
  expect(file.text).toContain("<svg");

  // The choice is shared: the Results mean chart follows it.
  await nav(page, "results");
  await page.locator("#rs-tab-profiles").click();
  await page.locator('[data-plot="mean"]').click();
  await expect(page.locator("#rs-mean-statistic")).toHaveValue("geometric");
  await expect(page.locator("#rs-profile-note")).toContainText("geometric mean");
  await healthy(page, monitor, "mean figure");
});

test("the grid pager is hidden unless the grid has more than one page", async ({ page }) => {
  const monitor = await open(page);
  await page.locator("#rs-tab-profiles").click();
  for (const plot of ["overlay", "mean"]) {
    await page.locator('[data-plot="' + plot + '"]').click();
    await expect(page.locator("#rs-grid-pager")).toBeHidden();
  }
  // Six profiles fit on one page of twelve.
  await page.locator('[data-plot="grid"]').click();
  await expect(page.locator("#rs-profile-chart .scatterlayer").first()).toBeVisible();
  await expect(page.locator("#rs-grid-pager")).toBeHidden();
  await healthy(page, monitor, "pager hidden");
});
