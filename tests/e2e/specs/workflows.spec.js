// Multi-step journeys - the sequences a real analyst walks through, including
// the awkward ones (bad files, wrong column choices, extreme rules, deep
// links, small screens). After every step the shared invariants are checked:
// no uncaught exceptions or server errors, every rejected request is
// explained to the user, exactly one view visible and consistent with the
// nav, no "undefined"/"NaN" text, nothing left busy, charts rendered, no
// horizontal scroll, every control named.
//
// The pseudo-random counterpart lives in fuzz.spec.js.
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");
const { EDGE_FILES, good, multiDose } = require("../helpers/fixtures");

// Each test resets the dataset itself, so a failure must not skip the rest.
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

async function open(page, demo) {
  // The server holds one dataset for everyone; put it in a known state.
  const response = await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/" + (demo || "cohort_sample.csv"), { data: {} });
  expect(response.ok(), "reset dataset: " + response.status() + " " + (await response.text())).toBeTruthy();
  const monitor = attachMonitor(page);
  await page.goto(baseUrl);
  await expect(page.locator("#preview-card")).toBeVisible();
  await expect(page.locator("#qc-card")).toBeVisible();
  return monitor;
}

async function healthy(page, monitor, label, opts) {
  await settle(page);
  const { problems } = await checkInvariants(page, monitor, opts);
  expect(problems, label).toEqual([]);
}

// <details> keeps its open state across navigation; set it rather than toggle it.
const openDetails = (page, selector) => page.locator(selector).evaluate((d) => { d.open = true; });

const settleAfterLoad = (page) => settle(page);

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

async function upload(page, name, csv) {
  await page.locator("#upload-input").setInputFiles({ name, mimeType: "text/csv", buffer: Buffer.from(csv, "utf8") });
}

test("full analysis journey: data -> profiles -> rules -> analyze -> results -> every results view", async ({ page }) => {
  const monitor = await open(page);
  await healthy(page, monitor, "data view");
  await expect(page.locator("#qc-card")).toHaveClass(/qc-(ok|warn)/);

  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await healthy(page, monitor, "profiles view");
  const thumbs = page.locator(".pv-thumb[data-id]:not([data-id=''])");
  const n = await thumbs.count();
  expect(n).toBeGreaterThan(1);
  await thumbs.nth(1).click();
  await healthy(page, monitor, "second profile selected");
  await page.locator("#pv-log").click();
  await page.keyboard.press("ArrowRight");
  await healthy(page, monitor, "log scale + next profile");

  await page.locator('#pv-rules [data-rule="min_points"]').fill("5");
  await healthy(page, monitor, "min_points 5");
  await page.locator('#pv-rules [data-rule="exclude_tmax"]').check();
  await page.locator('#pv-rules [data-rule="min_adjusted_r2"]').fill("0.9");
  await healthy(page, monitor, "stricter rules");
  await page.locator("#pv-rules-reset").click();
  await healthy(page, monitor, "rules reset");
  await expect(page.locator('#pv-rules [data-rule="min_points"]')).toHaveValue("3");

  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await expect(page.locator("#codegen-output")).toContainText("metrics = c(");
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#panel-results")).toBeVisible();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await healthy(page, monitor, "results parameters");
  expect(await page.locator("#rs-params tbody tr").count()).toBe(n);

  await page.locator("#rs-filter").fill("no-such-subject");
  await expect(page.locator("#rs-params")).toContainText("No profiles match");
  await page.locator("#rs-filter").fill("");
  await page.locator("#rs-params th").nth(2).click();
  await page.locator("#rs-params th").nth(2).click();
  await healthy(page, monitor, "filter and sort");

  await page.locator("#rs-tab-summary").click();
  await expect(page.locator("#rs-summary tbody tr").first()).toBeVisible();
  await healthy(page, monitor, "summary");
  await page.locator("#rs-tab-profiles").click();
  for (const plot of ["mean", "grid", "overlay"]) {
    await page.locator('[data-plot="' + plot + '"]').click();
    await healthy(page, monitor, "profiles plot: " + plot);
  }
  await page.locator("#rs-log").click();
  await page.locator('[data-plot="grid"]').click();
  await healthy(page, monitor, "grid on log scale");
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "boxplots");
  await page.locator("#rs-box-picker .chip").first().click();
  await healthy(page, monitor, "boxplot chip toggled off");
});

test("data errors block the analysis, and fixing the data unblocks it", async ({ page }) => {
  const monitor = await open(page);
  const clock = EDGE_FILES.find((f) => f.name === "clock-times.csv");
  await upload(page, clock.name, clock.csv);
  await expect(page.locator("#qc-card")).toHaveClass(/qc-error/);
  await healthy(page, monitor, "after uploading clock-time data");

  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await expect(page.locator("#an-blocked")).toBeVisible();
  await healthy(page, monitor, "analyze view while blocked");

  await nav(page, "results");
  await expect(page.locator("#rs-empty")).toBeVisible();
  await healthy(page, monitor, "results empty state");

  await nav(page, "data");
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await expect(page.locator("#qc-card")).not.toHaveClass(/qc-error/);
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await expect(page.locator("#an-blocked")).toBeHidden();
  await healthy(page, monitor, "unblocked");
});

test("wrong column choices are survivable on every view", async ({ page }) => {
  const monitor = await open(page);
  // Time := the subject-ID column (text), concentration := route (text).
  await page.locator('[data-mapping-role="time"]').selectOption("USUBJID");
  await page.locator('[data-mapping-role="concentration"]').selectOption("ROUTE");
  await healthy(page, monitor, "nonsense mapping on Data");
  for (const view of ["profiles", "codegen", "results"]) {
    await nav(page, view);
    await healthy(page, monitor, "nonsense mapping on " + view);
  }
  // Even if the button is enabled, running must fail politely, not hang.
  await nav(page, "codegen");
  if (await page.locator("#codegen-preview").isEnabled()) {
    await page.locator("#codegen-preview").click();
    await healthy(page, monitor, "run with nonsense mapping");
  }
  await nav(page, "data");
  await page.locator('[data-mapping-role="time"]').selectOption("ACTUAL_TIME");
  await page.locator('[data-mapping-role="concentration"]').selectOption("CONC");
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await healthy(page, monitor, "mapping restored");
});

test("mapping and theme survive a reload; deep links and history behave", async ({ page }) => {
  const monitor = await open(page);
  await page.locator('[data-mapping-role="dose"]').selectOption("");
  await page.locator("#theme-toggle").click(); // auto -> light
  await page.locator("#theme-toggle").click(); // light -> dark
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(page.locator("#preview-card")).toBeVisible();
  await expect(page.locator('[data-mapping-role="dose"]')).toHaveValue("");
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await healthy(page, monitor, "after reload");

  await page.goto(baseUrl + "#/results");
  await expect(page.locator("#rs-empty")).toBeVisible();
  await page.goto(baseUrl + "#/nope");
  await expect(page.locator("#panel-data")).toBeVisible();
  await healthy(page, monitor, "deep links");

  const order = ["profiles", "codegen", "morphometry", "fim", "outliers"];
  for (const view of order) {
    await nav(page, view);
  }
  for (let i = order.length - 2; i >= 0; i--) {
    await page.goBack();
    await expect(page.locator("#panel-" + order[i])).toBeVisible();
    await healthy(page, monitor, "back to " + order[i]);
  }
});

test("rules that reject every window degrade gracefully through to the results", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "profiles");
  await page.locator('#pv-rules [data-rule="min_points"]').fill("99");
  await expect(page.locator("#pv-counts")).toContainText(/^0 of \d+ profiles/);
  await expect(page.locator("#pv-summary")).toContainText("No terminal phase");
  await healthy(page, monitor, "no terminal phases");
  await page.keyboard.press("ArrowRight");
  await page.locator("#pv-line").click();
  await healthy(page, monitor, "stepping with no terminal phase");

  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await expect(page.locator("#rs-notes .banner-warn")).toBeVisible();
  await expect(page.locator("#rs-params td.cell-na").first()).toBeVisible();
  await healthy(page, monitor, "results with missing half-lives");
  await page.locator("#rs-tab-summary").click();
  await healthy(page, monitor, "summary with empty parameters");
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "boxplots with empty parameters");
});

test("phone-sized journey has no horizontal overflow on any view", async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 800 });
  const monitor = await open(page);
  await healthy(page, monitor, "phone: data");
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await healthy(page, monitor, "phone: profiles");
  await nav(page, "codegen");
  await healthy(page, monitor, "phone: analyze");
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await healthy(page, monitor, "phone: results", { allowOverflow: false });
  for (const pane of ["summary", "profiles", "boxplots"]) {
    await page.locator("#rs-tab-" + pane).click();
    await healthy(page, monitor, "phone: results " + pane);
  }
});

test("a large cohort stays responsive", async ({ page }) => {
  const monitor = await open(page);
  const big = EDGE_FILES.find((f) => f.name === "many-subjects.csv");
  await upload(page, big.name, big.csv);
  await expect(page.locator("#data-stats")).toContainText("150");
  await nav(page, "profiles");
  await expect(page.locator(".pv-thumb[data-id]")).toHaveCount(151, { timeout: 30000 });
  await healthy(page, monitor, "150 profiles in the viewer");
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 60000 });
  await page.locator("#rs-tab-profiles").click();
  await page.locator('[data-plot="grid"]').click();
  await expect(page.locator("#rs-grid-pager")).toBeVisible();
  await page.locator("#rs-grid-next").click();
  await healthy(page, monitor, "grid page 2 of many");
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "boxplots with 150 subjects");
});

// One test per awkward file so a failure names the file. Each is uploaded,
// then the analyst carries on as if nothing were wrong.
for (const file of EDGE_FILES) {
  test("edge file: " + file.name, async ({ page }) => {
    const monitor = await open(page);
    const before = await page.locator("#dataset-label").textContent();
    await upload(page, file.name, file.csv);
    await settle(page);

    if (file.rejected) {
      // A refused upload changes nothing, and says so.
      await expect(page.locator("#dataset-label")).toHaveText(before);
      const { problems, seen } = await checkInvariants(page, monitor);
      expect(problems, "rejected upload " + file.name).toEqual([]);
      return;
    }

    await healthy(page, monitor, "after upload of " + file.name);
    if (file.qc) {
      const expected = { error: /qc-error/, warning: /qc-warn/, none: /qc-ok/ }[file.qc];
      await expect(page.locator("#qc-card"), file.name + " QC severity").toHaveClass(expected);
    }
    for (const view of ["profiles", "codegen"]) {
      await nav(page, view);
      await healthy(page, monitor, file.name + ": " + view);
    }
    if (await page.locator("#codegen-preview").isEnabled()) {
      await page.locator("#codegen-preview").click();
      await healthy(page, monitor, file.name + ": run analysis");
      for (const pane of ["summary", "profiles", "boxplots"]) {
        if (await page.locator("#rs-tab-" + pane).isVisible()) {
          await page.locator("#rs-tab-" + pane).click();
          await healthy(page, monitor, file.name + ": results " + pane);
        }
      }
    } else {
      await expect(page.locator("#an-blocked")).toBeVisible();
    }
  });
}


// ---- Terminal phase only when it is an estimand ------------------------------

test("without half-life-dependent parameters the terminal machinery stays out of the way", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "codegen");
  await page.locator('[data-preset="none"]').click();
  for (const metric of ["cmax", "tmax", "auclast"]) {
    await page.locator('#codegen-form input[name="metric_' + metric + '"]').check();
  }
  // The rules fold away and drop out of the generated call.
  await expect(page.locator("#an-terminal")).not.toHaveAttribute("open", "");
  await expect(page.locator("#an-terminal-status")).toContainText("not used");
  await page.locator('#codegen-form input[name="terminal_min_points"]').fill("9", { force: true }).catch(() => {});
  await expect(page.locator("#codegen-output")).not.toContainText("terminal_rules");
  await healthy(page, monitor, "analyze without terminal parameters");

  await nav(page, "profiles");
  await expect(page.locator(".pv-thumb[data-id]").first()).toBeVisible();
  await expect(page.locator("#pv-rules-card")).toBeHidden();
  await expect(page.locator("#pv-line")).toBeHidden();
  await expect(page.locator("#pv-terminal-note")).toBeVisible();
  await expect(page.locator("#pv-terminal-note")).toContainText("No terminal phase is being estimated");
  await expect(page.locator(".pv-thumb-badge .badge-ok, .pv-thumb-badge .badge-warn")).toHaveCount(0);
  await expect(page.locator("#pv-chart")).not.toContainText("Terminal regression");
  await expect(page.locator("#pv-summary")).not.toContainText("Half-life");
  await expect(page.locator("#pv-summary")).toContainText("Cmax");
  await healthy(page, monitor, "profiles without terminal phase");

  // One click brings it back.
  await page.locator("#pv-terminal-note-action").click();
  await expect(page.locator("#pv-rules-card")).toBeVisible();
  await expect(page.locator("#pv-summary")).toContainText("Half-life");
  await healthy(page, monitor, "terminal phase requested again");
});

test("sparse data: exposure parameters work, and nothing pretends a half-life is possible", async ({ page }) => {
  const monitor = await open(page);
  const sparse = ["USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE"];
  for (let s = 1; s <= 5; s++) {
    sparse.push("P" + s + ",1," + (10 + s) + ",100,extravascular", "P" + s + ",4," + (3 + s) + ",100,extravascular");
  }
  await upload(page, "sparse.csv", sparse.join("\n") + "\n");
  await expect(page.locator("#qc-card")).toBeVisible();
  await nav(page, "codegen");
  await page.locator('[data-preset="none"]').click();
  await page.locator('#codegen-form input[name="metric_cmax"]').check();
  await page.locator('#codegen-form input[name="metric_auclast"]').check();
  // Terminal parameters not requested: the sparse-data warning is not raised at all.
  await nav(page, "data");
  await expect(page.locator("#qc-list")).not.toContainText("terminal phase (half-life)");
  await expect(page.locator("#qc-card")).not.toHaveClass(/qc-warn/);
  await healthy(page, monitor, "sparse data, exposure only");

  await nav(page, "codegen");
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr")).toHaveCount(5);
  await healthy(page, monitor, "sparse results");

  // Ask for a half-life anyway: now the data is said to be unable to support it.
  await nav(page, "codegen");
  await page.locator('#codegen-form input[name="metric_half_life"]').check();
  await nav(page, "profiles");
  await expect(page.locator("#pv-terminal-note")).toContainText("Not enough points");
  await expect(page.locator("#pv-rules-card")).toBeHidden();
  await healthy(page, monitor, "sparse data with half-life requested");
});

// ---- Exclusions: by hand and by rule, respected everywhere -------------------

test("a hand-excluded point is struck out, left out of the line and fit, and reaches the analysis", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  const half = async () => Number((await page.locator("#pv-summary .stat", { hasText: "Half-life" }).locator("dd").textContent()).trim());
  const before = await half();

  await openDetails(page, "#pv-exclusions");
  await expect(page.locator("#pv-exclusions-body")).toContainText("No observations are excluded");
  // The Points table is the accessible route to the same action as clicking the plot.
  await openDetails(page, "details:has(> summary:text-is('Points'))");
  const lastRow = page.locator("#pv-points tbody tr").last();
  await lastRow.getByRole("button", { name: /^Exclude/ }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (1)");
  await healthy(page, monitor, "after excluding the last point");

  // Struck out in the table, absent from the fit, half-life recomputed.
  await expect(page.locator("#pv-points tbody tr.row-excluded")).toHaveCount(1);
  await expect(page.locator("#pv-chart")).toContainText("Excluded");
  expect(await half()).not.toBeCloseTo(before, 6);
  await expect(page.locator("#pv-exclusions-body")).toContainText("1 manual");
  await expect(page.locator("#pv-exclusions-body pre")).toContainText("OPNCA_EXCLUDED");
  await expect(page.locator(".pv-thumb-badge").first()).toContainText("excl");

  // It is passed to the analysis and the results notice it.
  await nav(page, "data");
  await expect(page.locator('[data-mapping-role="excluded"]')).toHaveValue("OPNCA_EXCLUDED");
  await nav(page, "codegen");
  await expect(page.locator("#codegen-output")).toContainText('excluded = "OPNCA_EXCLUDED"');
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await page.locator("#rs-tab-profiles").click();
  await expect(page.locator("#rs-profile-note")).toContainText("1 excluded observation");
  await healthy(page, monitor, "results with an exclusion");

  // Changing exclusions afterwards makes the results stale, visibly.
  await nav(page, "profiles");
  await openDetails(page, "#pv-exclusions");
  await page.getByRole("button", { name: "Restore all" }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (0)");
  await nav(page, "results");
  await expect(page.locator("#rs-notes")).toContainText("changed after this analysis ran");
  await healthy(page, monitor, "stale results flagged");
});

test("rule-based and manual exclusions coexist, with their sources", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "outliers");
  await expect(page.locator("#panel-outliers")).toContainText("Screening only flags");
  await page.getByRole("button", { name: "Screen for outliers" }).click();
  await expect(page.locator("#status")).toHaveText(/Outlier screening complete\./, { timeout: 30000 });
  const tier1 = page.getByRole("button", { name: "Exclude these points" });
  const haveRule = await tier1.isEnabled();
  if (haveRule) {
    await tier1.click();
    await expect(page.locator("#outliers-exclusions")).toContainText("rule: tier 1");
  }
  await nav(page, "profiles");
  await page.locator(".pv-thumb[data-id]:not([data-id=''])").nth(1).click();
  await openDetails(page, "details:has(> summary:text-is('Points'))");
  await page.locator("#pv-points tbody tr").nth(2).getByRole("button", { name: /^Exclude/ }).click();
  await openDetails(page, "#pv-exclusions");
  await expect(page.locator("#pv-exclusions-body")).toContainText("manual");
  if (haveRule) {
    await expect(page.locator("#pv-exclusions-body")).toContainText("rule: tier 1");
  }
  await healthy(page, monitor, "mixed exclusions");
  await page.locator("#pv-exclusions-body").getByRole("button", { name: "Restore all" }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (0)");
});

test("clicking a point on the plot excludes it, and clicking the cross restores it", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  const pointCentre = async (trace) => {
    const box = await page.locator("#pv-chart .scatterlayer .trace").nth(trace).locator(".points path").last().boundingBox();
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  };
  // Trace 0 is the connecting line, 1 the open markers, 2 the points in the fit.
  const target = await pointCentre(2);
  await page.mouse.click(target.x, target.y);
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (1)", { timeout: 15000 });
  await settleAfterLoad(page);
  await expect(page.locator("#pv-chart")).toContainText("Excluded");
  await healthy(page, monitor, "after clicking a point");

  // The struck-out markers are the last trace that has any (the regression
  // line after them has none); clicking one restores the point.
  const cross = await page.evaluate(() => {
    const withPoints = Array.from(document.querySelectorAll("#pv-chart .scatterlayer .trace"))
      .filter((t) => t.querySelectorAll(".points path").length > 0);
    const path = withPoints[withPoints.length - 1].querySelector(".points path");
    const box = path.getBoundingClientRect();
    return { x: box.x + box.width / 2, y: box.y + box.height / 2 };
  });
  await page.mouse.click(cross.x, cross.y);
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (0)", { timeout: 15000 });
  await healthy(page, monitor, "after restoring by clicking");
});

test("code panels are highlighted, copyable and stay plain text", async ({ page, context }) => {
  await context.grantPermissions(["clipboard-read", "clipboard-write"]);
  const monitor = await open(page);
  await nav(page, "codegen");
  await expect(page.locator("#codegen-output .tok-function").first()).toBeVisible();
  await expect(page.locator("#codegen-output .tok-string").first()).toBeVisible();
  const code = await page.locator("#codegen-output").textContent();
  expect(code).toMatch(/^# Example data bundled with the package\ncohort_sample <- read\.csv\(system\.file\("extdata", "cohort_sample\.csv", package = "opnca"\)\)\n\nfit <- opnca\(\n  cohort_sample,/);
  await page.locator("#codegen-copy").click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toBe(code);

  await nav(page, "profiles");
  await openDetails(page, "#pv-code-wrap");
  await expect(page.locator("#pv-code pre")).toContainText("terminal_candidates(fit)");
  await page.locator("#pv-code .code-copy").click();
  expect(await page.evaluate(() => navigator.clipboard.readText())).toContain("terminal_candidates(fit)");
  await healthy(page, monitor, "code blocks");
});

test("the app recovers after all of the above", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "codegen");
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await healthy(page, monitor, "clean run after edge cases");
});

// ---- Export ---------------------------------------------------------------

async function download(page, trigger) {
  const [file] = await Promise.all([page.waitForEvent("download"), trigger()]);
  const path = await file.path();
  return { name: file.suggestedFilename(), text: require("fs").readFileSync(path, "utf8"), size: require("fs").statSync(path).size, path };
}

async function runStandard(page, expectedView) {
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await nav(page, expectedView || "export");
}

test("export: nothing to export before an analysis, then tables, record and script match the run", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "export");
  await expect(page.locator("#ex-empty")).toBeVisible();
  await expect(page.locator("#ex-body")).toBeHidden();
  await healthy(page, monitor, "export view, no results");

  // Exclude one point by hand so the record has something to say about it.
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await openDetails(page, "details:has(> summary:text-is('Points'))");
  await page.locator("#pv-points tbody tr").last().getByRole("button", { name: /^Exclude/ }).click();
  await expect(page.locator("#pv-exclusions > summary")).toHaveText("Exclusions (1)");
  await runStandard(page);
  await expect(page.locator("#ex-body")).toBeVisible();
  await expect(page.locator("#ex-facts")).toContainText("1 (1 manual)");
  await healthy(page, monitor, "export view with results");

  await nav(page, "results");
  const nProfiles = await page.locator("#rs-params tbody tr").count();
  await nav(page, "export");

  const wide = await download(page, () => page.locator("#ex-wide").click());
  expect(wide.name).toMatch(/^opnca-parameters-wide-\d{8}\.csv$/);
  const wideRows = wide.text.trim().split("\r\n");
  // Dose and Route are available grouping metadata, so every per-profile table carries them.
  expect(wideRows[0]).toMatch(/^profile_id,DOSE,ROUTE,cmax \(/);
  expect(wideRows.length - 1).toBeGreaterThan(1);
  expect(wide.text).not.toMatch(/NaN|undefined|null/);
  expect(wideRows.length - 1).toBe(nProfiles);

  const long = await download(page, () => page.locator("#ex-long").click());
  expect(long.text.split("\r\n")[0]).toBe("profile_id,DOSE,ROUTE,metric,value,unit,status");
  // The summary is the package's summary(fit, by = ) for the selected view (None here).
  const summary = await download(page, () => page.locator("#ex-summary").click());
  expect(summary.name).toMatch(/^opnca-summary-by-all-profiles-\d+\.csv$/);
  expect(summary.text.split("\r\n")[0]).toMatch(/^grouping,metric,estimand,sensitivity_index,/);

  const rec = await download(page, () => page.locator("#ex-record").click());
  const json = JSON.parse(rec.text);
  expect(json.data.md5).toMatch(/^[0-9a-f]{32}$/);
  expect(json.opnca_version).toMatch(/^\d+\.\d+/);
  expect(json.exclusions.count).toBe(1);
  expect(json.exclusions.observations[0].source).toBe("manual");
  expect(json.terminal_rules.min_points).toBe(3);
  expect(json.settings.metrics).toContain("half_life");
  expect(json.script).toBeUndefined();

  const script = await download(page, () => page.locator("#ex-script").click());
  expect(script.name).toMatch(/\.R$/);
  expect(script.text).toContain("library(opnca)");
  expect(script.text).toContain("OPNCA_EXCLUDED");
  expect(script.text).toContain("fit <- opnca(");
  expect(script.text).toContain(json.data.md5);
  await expect(page.locator("#ex-code .tok-function").first()).toBeVisible();
  await healthy(page, monitor, "after downloads");

  // Changing exclusions afterwards makes the export stale, visibly.
  await nav(page, "profiles");
  await openDetails(page, "#pv-exclusions");
  await page.getByRole("button", { name: "Restore all" }).click();
  await nav(page, "export");
  await expect(page.locator("#ex-stale")).toBeVisible();
  await healthy(page, monitor, "stale export flagged");
});

test("export: figures download as PNG and SVG, and CSV cells are safe for spreadsheets", async ({ page }) => {
  const monitor = await open(page);
  await runStandard(page);

  const png = await download(page, () => page.locator("#ex-fig-go").click());
  expect(png.name).toMatch(/^opnca-profiles-\d{8}\.png$/);
  expect(png.size).toBeGreaterThan(5000);

  await page.locator("#ex-fig-format").selectOption("svg");
  await page.locator("#ex-fig-scale").selectOption("log");
  const svg = await download(page, () => page.locator("#ex-fig-go").click());
  expect(svg.name).toMatch(/\.svg$/);
  expect(svg.text).toContain("<svg");

  await page.locator("#ex-fig").selectOption("box");
  await expect(page.locator("#ex-fig-metric-wrap")).toBeVisible();
  await expect(page.locator("#ex-fig-scale-wrap")).toBeHidden();
  await page.locator("#ex-fig-metric").selectOption("cmax");
  const box = await download(page, () => page.locator("#ex-fig-go").click());
  expect(box.name).toMatch(/^opnca-box-cmax-\d{8}\.svg$/);
  await healthy(page, monitor, "figures exported");

  // A subject id that looks like a formula must not become one in Excel.
  const csv = "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n" +
    [0, 0.5, 1, 2, 4, 8, 12].map((t, i) => "=SUM(A1),\"" + t + "\"," + [0, 5, 9, 6, 3, 1.4, 0.7][i] + ",100,ORAL").join("\n") + "\n";
  await nav(page, "data");
  await upload(page, "formula.csv", csv);
  await expect(page.locator("#preview-card")).toBeVisible();
  await settle(page);
  await runStandard(page);
  const wide = await download(page, () => page.locator("#ex-wide").click());
  expect(wide.text).toContain("'=SUM(A1)");
  await healthy(page, monitor, "formula-like id exported safely");
});

test("export: the record leaves terminal rules out when they were not an estimand", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "codegen");
  await page.locator('[data-preset="none"]').click();
  for (const metric of ["cmax", "tmax", "auclast"]) {
    await page.locator('#codegen-form input[name="metric_' + metric + '"]').check();
  }
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible();
  await nav(page, "export");
  await expect(page.locator("#ex-facts")).toContainText("not used");
  const rec = await download(page, () => page.locator("#ex-record").click());
  expect(JSON.parse(rec.text).terminal_rules).toBeNull();
  const script = await download(page, () => page.locator("#ex-script").click());
  expect(script.text).not.toContain("terminal_rules");
  await healthy(page, monitor, "export without terminal rules");
});

// ---- Results: missing values and dose groups ------------------------------

async function uploadMultiDose(page) {
  await nav(page, "data");
  await upload(page, "multi-dose.csv", multiDose());
  await expect(page.locator("#dataset-label")).toContainText("88 rows");
  await settle(page);
}

test("results: profiles without a terminal phase show dashes with a reason, and summaries count only real values", async ({ page }) => {
  const monitor = await open(page);
  await uploadMultiDose(page);
  await runStandard(page, "results");
  await expect(page.locator("#rs-params tbody tr")).toHaveCount(12);
  await healthy(page, monitor, "multi-dose results");

  // The two short profiles have no half-life / AUCinf, and the table says why.
  const short = page.locator("#rs-params tbody tr", { hasText: "D200-3" });
  const halfLifeCol = (await page.locator("#rs-params th", { hasText: "t½" }).evaluate((th) => th.cellIndex));
  const cell = short.locator("td").nth(halfLifeCol);
  await expect(cell).toHaveText("—");
  await expect(cell).toHaveClass(/cell-na/);
  expect(await cell.getAttribute("title")).toMatch(/not|no|terminal|identif/i);
  await expect(page.locator("#rs-notes")).toContainText(/could not be calculated|missing|not available/i);

  // Cmax is there for everyone; t½ has 10 values, not 12.
  // (The None view: one row per parameter. Columns are Parameter, Profiles, n, Not available, ...)
  await page.locator("#rs-group").selectOption("none");
  await page.locator("#rs-tab-summary").click();
  const rowFor = (label) => page.locator("#rs-summary tbody tr", { hasText: label }).first();
  await expect(rowFor("Cmax").locator("td").nth(1)).toHaveText("12");
  await expect(rowFor("Cmax").locator("td").nth(2)).toHaveText("12");
  await expect(rowFor("t½").locator("td").nth(1)).toHaveText("12");
  await expect(rowFor("t½").locator("td").nth(2)).toHaveText("10");
  await healthy(page, monitor, "summary with missing half-lives");

  // Sorting puts the dashes last in either direction.
  await page.locator("#rs-tab-params").click();
  await page.locator("#rs-params th", { hasText: "t½" }).click();
  await expect(page.locator("#rs-params tbody tr").last().locator("td").nth(halfLifeCol)).toHaveText("—");
  await page.locator("#rs-params th", { hasText: "t½" }).click();
  await expect(page.locator("#rs-params tbody tr").last().locator("td").nth(halfLifeCol)).toHaveText("—");

  // A boxplot of a parameter nobody has must say so instead of drawing nothing.
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "boxplots with missing values");
});

test("results: the Dose view splits the table, statistics and plots, and None restores them", async ({ page }) => {
  const monitor = await open(page);
  // The cohort demo has a single dose: Dose and Route are still offered as views, and the default is None.
  await runStandard(page, "results");
  expect(await page.locator("#rs-group option").evaluateAll((o) => o.map((x) => x.value))).toEqual(["none", "dose", "route"]);
  await expect(page.locator("#rs-group")).toHaveValue("none");

  // Several doses: Dose is the documented initial default.
  await uploadMultiDose(page);
  await runStandard(page, "results");
  await expect(page.locator("#rs-group")).toHaveValue("dose");
  await expect(page.locator("#rs-params th", { hasText: /^DOSE$/ })).toHaveCount(1);
  const doses = await page.locator("#rs-params tbody tr td:nth-child(2)").allTextContents();
  expect(new Set(doses)).toEqual(new Set(["50", "100", "200"]));
  await healthy(page, monitor, "grouped parameters");

  // Summary: the package's summary(fit, by = DOSE), one row per parameter and dose.
  await page.locator("#rs-tab-summary").click();
  const cmaxRows = page.locator("#rs-summary tbody tr", { hasText: "Cmax" });
  await expect(cmaxRows).toHaveCount(3);
  expect(await cmaxRows.locator("td:nth-child(2)").allTextContents()).toEqual(["50", "100", "200"]);
  // Profiles, n, not available, mean: dose-ordered means.
  const means = (await cmaxRows.locator("td:nth-child(6)").allTextContents()).map(Number);
  expect(means[0]).toBeLessThan(means[1]);
  expect(means[1]).toBeLessThan(means[2]);
  const halfRows = page.locator("#rs-summary tbody tr", { hasText: "t½" });
  expect(await halfRows.locator("td:nth-child(4)").allTextContents()).toEqual(["4", "4", "2"]);
  await healthy(page, monitor, "grouped summary");

  // Plots: one colour per dose in the overlay, one box per dose.
  await page.locator("#rs-tab-profiles").click();
  await page.locator('[data-plot="overlay"]').click();
  await expect(page.locator("#rs-profile-chart .legend .traces")).toHaveCount(3);
  await healthy(page, monitor, "grouped overlay");
  await page.locator('[data-plot="mean"]').click();
  // The mean is R's, and R is told the time basis (opnca-r#50): nothing is drawn until it is chosen.
  await expect(page.locator("#rs-profile-note")).toContainText("Choose the time");
  await page.locator("#rs-mean-time-basis").selectOption("actual");
  await expect(page.locator("#rs-profile-chart .legend .traces")).toHaveCount(3);
  await healthy(page, monitor, "grouped mean plot");
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "grouped boxplots");

  // Back to None: everything returns to one row per parameter.
  await page.locator("#rs-group").selectOption("none");
  await page.locator("#rs-tab-summary").click();
  await expect(page.locator("#rs-summary tbody tr", { hasText: "Cmax" })).toHaveCount(1);
  await healthy(page, monitor, "ungrouped again");
});

test("reloading on the Profiles view loads it, and honours sparse data without showing terminal machinery", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await page.reload();
  // The first view is announced to every script, so the viewer loads by itself.
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await expect(page.locator("#pv-rules-card")).toBeVisible();
  await healthy(page, monitor, "profiles view after reload");

  const rows = [];
  for (let i = 1; i <= 4; i++) { [0, 1, 2].forEach((t) => rows.push("S" + i + "," + t + "," + [0, 9, 5][t] + ",100,ORAL")); }
  await nav(page, "data");
  await upload(page, "sparse3.csv", "USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE\n" + rows.join("\n") + "\n");
  await expect(page.locator("#dataset-label")).toContainText("12 rows");
  await nav(page, "profiles");
  await expect(page.locator("#pv-rules-card")).toBeHidden();
  await page.reload();
  await expect(page.locator("#pv-terminal-note")).toBeVisible();
  await expect(page.locator("#pv-rules-card")).toBeHidden();
  await healthy(page, monitor, "sparse data, profiles view after reload");
});

// ---- Advanced tools: Morphometry, FIM, Outliers ---------------------------

async function runTool(page, tool, done) {
  await nav(page, tool);
  await page.locator("#panel-" + tool + " button[type=submit]").click();
  await expect(page.locator("#panel-" + tool + " [id$='-result']")).toBeVisible({ timeout: 120000 });
  await expect(page.locator("#panel-" + tool + " button.busy")).toHaveCount(0, { timeout: 120000 });
  await settle(page);
}

test("morphometry: settings stay out of the way, the tables follow the selected subject, new data resets the view", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "morphometry");
  await expect(page.locator("#morphometry-empty")).toBeVisible();
  await expect(page.locator("#morphometry-result")).toBeHidden();
  // Only the summary lines of the settings are visible until asked for.
  await expect(page.locator("#panel-morphometry details.an-group[open]")).toHaveCount(0);
  await expect(page.locator('#panel-morphometry input[name="mcmc_draws"]')).toBeHidden();
  await healthy(page, monitor, "morphometry before running");

  // Changing a setting changes the code that will run.
  await openDetails(page, "#morphometry-form > details.tool-settings >> nth=0");
  await openDetails(page, "#morphometry-form details.an-group:has(summary:text('MCMC'))");
  await page.locator('input[name="mcmc_draws"]').fill("7");
  await expect(page.locator("#morphometry-code-output")).toContainText("mcmc_draws = 7L");

  await runTool(page, "morphometry");
  await expect(page.locator("#morphometry-summary .stat")).toHaveCount(4);
  await expect(page.locator("#morphometry-empty")).toBeHidden();
  await healthy(page, monitor, "morphometry result");
  const all = await page.locator("#morphometry-tables tbody tr").count();
  expect(all).toBeGreaterThan(6);

  await page.locator("#morphometry-profile-selector .subject-chip").nth(2).click();
  const one = await page.locator("#morphometry-tables tbody tr td:first-child").allTextContents();
  expect(one.length).toBeGreaterThan(0);
  expect(one.length).toBeLessThan(all);
  expect(new Set(one).size).toBe(1);
  await page.locator("#morphometry-tables [role=tab]", { hasText: "Cohort features" }).click();
  await expect(page.locator("#morphometry-tables [role=tabpanel]:visible tbody tr")).toHaveCount(1);
  await healthy(page, monitor, "morphometry, one subject");

  // A different dataset makes the old curves meaningless.
  await nav(page, "data");
  await upload(page, "other.csv", good(3));
  await expect(page.locator("#dataset-label")).toContainText("24 rows");
  await nav(page, "morphometry");
  await expect(page.locator("#morphometry-empty")).toBeVisible();
  await expect(page.locator("#morphometry-result")).toBeHidden();
  await healthy(page, monitor, "morphometry after new data");
});

test("fim: each mode says what it does, results come as tabs, and initial estimates are copyable code", async ({ page }) => {
  test.setTimeout(240000);
  const monitor = await open(page);
  await nav(page, "fim");
  await expect(page.locator("#fim-empty")).toBeVisible();
  const help = page.locator("#fim-mode-help");
  const cohortHelp = await help.textContent();
  await page.locator("#fim-mode-select").selectOption("profile");
  await expect(help).not.toHaveText(cohortHelp);
  await expect(page.locator("#fim-profile-selector")).toBeVisible();
  await page.locator("#fim-mode-select").selectOption("initial_estimates");
  await expect(page.locator("#fim-profile-selector")).toBeHidden();
  await healthy(page, monitor, "fim modes");

  // Starting values from NCA: no structure search, so no chart.
  await runTool(page, "fim");
  await expect(page.locator("#fim-chart-card")).toBeHidden();
  await expect(page.locator("#fim-summary")).toContainText("Refined parameters");
  await page.locator("#fim-tables [role=tab]", { hasText: "Initial estimates" }).click();
  await expect(page.locator("#fim-tables .code-block")).toBeVisible();
  await expect(page.locator("#fim-tables .code-block pre")).toContainText("$THETA");
  await page.locator("#fim-tables [role=tab]", { hasText: "nlmixr2" }).click();
  await expect(page.locator("#fim-tables .code-block pre:visible")).not.toContainText("$THETA");
  await page.locator("#fim-tables .code-copy:visible").click();
  await healthy(page, monitor, "fim initial estimates");

  // Cohort mode without the export option: the chart comes back, the summary
  // names the winner, and the estimates tab explains how to get the blocks.
  await page.locator("#fim-mode-select").selectOption("cohort");
  await openDetails(page, "#fim-form > details.tool-settings >> nth=0");
  await openDetails(page, "#fim-form details.an-group:has(summary:text('Initial estimates'))");
  await page.locator('input[name="export_ie"]').uncheck();
  await runTool(page, "fim");
  await expect(page.locator("#fim-chart-card")).toBeVisible();
  await expect(page.locator("#fim-summary")).toContainText("Recommended structure");
  await page.locator("#fim-tables [role=tab]", { hasText: "Initial estimates" }).click();
  await expect(page.locator("#fim-tables")).toContainText("were not requested");
  await healthy(page, monitor, "fim cohort result");
});

test("outliers: tiers report counts, exclusions can be applied and restored, and the views agree", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "outliers");
  await expect(page.locator("#outliers-empty")).toBeVisible();
  await expect(page.locator("#panel-outliers details.an-group[open]")).toHaveCount(0);
  await healthy(page, monitor, "outliers before running");

  await runTool(page, "outliers");
  for (const n of [1, 2, 3, 4, 5]) {
    await expect(page.locator("#ol-count-" + n)).toHaveText(/^\d+$/);
  }
  // The headline counts distinct flagged points; the rule hits (one per rule that fired on a
  // point) are the rows of the detail table and are stated separately.
  const flagged = Number(await page.locator("#ol-count-1").textContent());
  expect(flagged).toBeGreaterThan(0);
  const hitsTab = page.locator("#outliers-tables [role=tab]", { hasText: "Point rule hits" });
  const ruleHitRows = Number(await hitsTab.locator(".tab-count").textContent());
  expect(ruleHitRows).toBeGreaterThanOrEqual(flagged);
  await expect(page.locator("#ol-sub-1")).toContainText(ruleHitRows + " rule hit");
  await healthy(page, monitor, "outliers result");

  // Nothing is excluded until a button is pressed.
  await expect(page.locator("#outliers-exclusions")).toContainText("No observations are excluded");
  await page.locator("#outliers-apply-observation").click();
  await expect(page.locator("#outliers-exclusions")).toContainText(/excluded \(.*rule: tier 1/);
  await expect(page.locator("#outliers-result")).toBeVisible();   // the screening stays on screen
  await healthy(page, monitor, "tier 1 applied");

  // The Profiles view shows the same exclusions, with their source.
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await openDetails(page, "#pv-exclusions");
  await expect(page.locator("#pv-exclusions-body")).toContainText("rule: tier 1");
  await healthy(page, monitor, "profiles agree with outliers");

  await nav(page, "outliers");
  await page.getByRole("button", { name: "Restore all exclusions" }).click();
  await expect(page.locator("#outliers-exclusions")).toContainText("No observations are excluded");

  // Switching a tier off shows it as off rather than as a zero.
  await page.locator('input[name="run_observation"]').uncheck();
  await runTool(page, "outliers");
  await expect(page.locator("#ol-tier-1")).toHaveClass(/ol-off/);
  await expect(page.locator("#outliers-apply-observation")).toBeDisabled();
  await page.locator("#outliers-tables [role=tab]", { hasText: "Point rule hits" }).click();
  await expect(page.locator("#outliers-tables [role=tabpanel]:visible")).toContainText("switched off");
  await healthy(page, monitor, "tier 1 off");

  // A new dataset invalidates the screening.
  await nav(page, "data");
  await upload(page, "other.csv", good(4));
  await expect(page.locator("#dataset-label")).toContainText("32 rows");
  await nav(page, "outliers");
  await expect(page.locator("#outliers-empty")).toBeVisible();
  await healthy(page, monitor, "outliers after new data");
});

test("advanced tools survive data they cannot handle (too few profiles, one column of nothing)", async ({ page }) => {
  test.setTimeout(180000);
  const monitor = await open(page);
  await nav(page, "data");
  await upload(page, "one-subject.csv", good(1));
  await expect(page.locator("#dataset-label")).toContainText("8 rows");
  for (const tool of ["outliers", "morphometry"]) {
    await nav(page, tool);
    await page.locator("#panel-" + tool + " button[type=submit]").click();
    // Either it works or it explains itself; it never hangs busy or shows a blank result.
    await expect(page.locator("#panel-" + tool + " button.busy")).toHaveCount(0, { timeout: 60000 });
    const done = await page.locator("#panel-" + tool + " [id$='-result']").isVisible();
    const status = (await page.locator("#status").textContent()) || "";
    expect(done || /fail|error|need|least/i.test(status), tool + ": " + status).toBeTruthy();
    await healthy(page, monitor, tool + " with one profile");
  }
});

// ---- Review by profile, exclusions in Morphometry, startup race -----------

test("a demo clicked while the page is still starting up is the dataset that is shown", async ({ page }) => {
  for (let i = 0; i < 5; i++) {
    await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/theoph_sample.csv", { data: {} });
    await page.goto(baseUrl, { waitUntil: "commit" });
    await page.locator('[data-demo="cohort_sample.csv"]').click();
    await expect(page.locator("#dataset-chip")).toContainText("cohort_sample.csv (48 rows)");
    await page.waitForTimeout(1500);   // a late startup response must not overwrite it
    await expect(page.locator("#dataset-chip")).toContainText("cohort_sample.csv (48 rows)");
  }
});

test("outliers: review by profile - flagged points are proposed, ticks and unticks stage changes, apply commits only the difference", async ({ page }) => {
  const monitor = await open(page);
  await runTool(page, "outliers");
  const chip = (name) => page.locator("#outliers-profile-selector .subject-chip", { hasText: name });
  await expect(page.locator("#outliers-profile-selector .subject-chip")).toHaveCount(7);   // all + 6 profiles
  await expect(chip("cohort-03").locator(".subject-badge")).toBeVisible();
  await healthy(page, monitor, "review, all profiles");

  // All profiles: the list holds just the flagged points, all proposed.
  const flaggedPoints = Number(await page.locator("#ol-count-1").textContent());   // distinct points
  const proposed = Number(/^(\d+) to exclude/.exec(await page.locator("#ol-pending").textContent())[1]);
  expect(proposed).toBeGreaterThan(0);
  expect(proposed).toBe(flaggedPoints);   // every flagged point is proposed once, however many rules hit it
  await expect(page.locator("#ol-apply-selection")).toBeEnabled();

  // One profile: every point is listed; the flagged ones are ticked.
  await chip("cohort-03").click();
  await expect(page.locator("#ol-points tbody tr")).toHaveCount(8);
  const ticked = page.locator("#ol-points tbody input:checked");
  const nFlagged = await ticked.count();
  expect(nFlagged).toBeGreaterThanOrEqual(2);
  await expect(page.locator("#ol-profile-flags")).toContainText("extreme");

  // Keep the big peak (untick it), and add one point nobody flagged (tick it).
  const peakRow = page.locator("#ol-points tbody tr", { hasText: "265.056" });
  await peakRow.locator("input").uncheck();
  const plain = page.locator("#ol-points tbody tr:not(.row-flagged)").first();
  await plain.locator("input").check();
  await healthy(page, monitor, "review, edited selection");
  await expect(page.locator("#ol-reset-selection")).toBeEnabled();
  await page.locator("#ol-reset-selection").click();
  await expect(page.locator("#ol-reset-selection")).toBeDisabled();
  await expect(peakRow.locator("input")).toBeChecked();   // back to the screening's proposal
  await peakRow.locator("input").uncheck();
  await plain.locator("input").check();

  await page.locator("#ol-apply-selection").click();
  await expect(page.locator("#outliers-exclusions")).toContainText(/excluded/, { timeout: 15000 });
  await expect(page.locator("#outliers-exclusions")).toContainText("manual");
  await expect(page.locator("#outliers-exclusions")).toContainText("rule: tier 1");
  // The peak was kept on purpose: still not excluded, still unticked.
  await expect(peakRow.locator("input")).not.toBeChecked();
  await expect(peakRow).not.toHaveClass(/row-excluded/);
  await healthy(page, monitor, "review, applied");

  // The Profiles view agrees, and restoring from here removes one exclusion again.
  await nav(page, "profiles");
  await expect(page.locator("#pv-summary .stat").first()).toBeVisible();
  await openDetails(page, "#pv-exclusions");
  await expect(page.locator("#pv-exclusions-body")).toContainText("manual");
  await nav(page, "outliers");
  const excludedRows = page.locator("#ol-points tbody tr.row-excluded");
  const nBefore = await excludedRows.count();
  expect(nBefore).toBeGreaterThan(0);
  await excludedRows.first().locator("input").uncheck();
  await expect(page.locator("#ol-pending")).toContainText("1 to restore");
  await page.locator("#ol-apply-selection").click();
  await expect(page.locator("#ol-points tbody tr.row-excluded")).toHaveCount(nBefore - 1);

  // Whole-profile buttons stage every point of the profile.
  await page.getByRole("button", { name: "Tick all points", exact: true }).click();
  await expect(page.locator("#ol-points tbody input:checked")).toHaveCount(8);
  await page.getByRole("button", { name: "Untick all points", exact: true }).click();
  await expect(page.locator("#ol-points tbody input:checked")).toHaveCount(0);
  await healthy(page, monitor, "review, whole-profile buttons");
});

test("outliers: clicking a point on the review chart ticks and unticks it", async ({ page }) => {
  const monitor = await open(page);
  await runTool(page, "outliers");
  await page.locator("#outliers-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await expect(page.locator("#ol-points tbody tr")).toHaveCount(8);
  const peak = page.locator("#ol-points tbody tr", { hasText: "265.056" }).locator("input");
  await expect(peak).toBeChecked();
  // Plotly's click event, fired on the trace point that carries this row's key.
  const clickPeak = () => page.evaluate(() => {
    const gd = document.getElementById("outliers-chart");
    for (const trace of gd.data) {
      const at = (trace.customdata || []).findIndex((k) => /\|4\.000000$/.test(k));
      if (at >= 0) {
        gd.emit("plotly_click", { points: [{ customdata: trace.customdata[at], curveNumber: 0, pointNumber: at }] });
        return true;
      }
    }
    return false;
  });
  expect(await clickPeak()).toBe(true);
  await expect(peak).not.toBeChecked();
  expect(await clickPeak()).toBe(true);
  await expect(peak).toBeChecked();
  await healthy(page, monitor, "click-to-tick on the review chart");
});

test("morphometry: excluded observations are left out of the reconstruction, shown as such, and changes mark the run stale", async ({ page }) => {
  const monitor = await open(page);
  // Exclude cohort-03's peak through the outliers review, by hand.
  await runTool(page, "outliers");
  await page.locator("#outliers-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.locator("#ol-points tbody tr", { hasText: "265.056" }).locator("input").check();
  await page.locator("#ol-apply-selection").click();
  await expect(page.locator("#outliers-exclusions")).toContainText("excluded");

  await nav(page, "morphometry");
  await expect(page.locator("#morphometry-exclusions")).toContainText("left out of this analysis");
  await expect(page.locator("#morphometry-exclusions")).not.toHaveClass(/exclusion-note-warn/);
  await runTool(page, "morphometry");
  await expect(page.locator("#morphometry-chart-note")).toContainText("left out of the reconstruction");
  await expect(page.locator("#morphometry-profile-selector .subject-chip", { hasText: "cohort-03" }).locator(".subject-badge")).toBeVisible();
  await page.locator("#morphometry-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await expect(page.locator("#morphometry-chart")).toContainText("Excluded (not used)");
  const cmax = page.locator("#morphometry-tables tbody tr", { hasText: "Cmax" }).first();
  const observed = Number((await cmax.locator("td").nth(2).textContent()).replace(/,/g, ""));
  expect(observed).toBeLessThan(200);   // the 265 peak is not what was reconstructed
  await healthy(page, monitor, "morphometry with an exclusion");

  // Not using the flag column while observations are excluded is called out.
  await openDetails(page, "#morphometry-form > details.tool-settings >> nth=0");
  await openDetails(page, "#morphometry-form details.an-columns");
  await page.locator('#morphometry-form select[name="excluded"]').selectOption("");
  await expect(page.locator("#morphometry-exclusions")).toHaveClass(/exclusion-note-warn/);
  await expect(page.locator("#morphometry-exclusions")).toContainText("still used");
  await page.locator('#morphometry-form select[name="excluded"]').selectOption("OPNCA_EXCLUDED");

  // Changing exclusions afterwards makes the run stale, without losing it.
  await nav(page, "outliers");
  await page.getByRole("button", { name: "Restore all exclusions" }).click();
  await expect(page.locator("#outliers-exclusions")).toContainText("No observations are excluded");
  await nav(page, "morphometry");
  await expect(page.locator("#morphometry-result")).toBeVisible();
  await expect(page.locator("#morphometry-stale")).toBeVisible();
  await healthy(page, monitor, "morphometry run marked stale");
});

test("an excluded interior point is bridged: the Results AUClast equals the deleted-row value, and Morphometry agrees", async ({ page }) => {
  // mantra-opnca/opnca#48: the engine used to drop the adjacent interval's area, halving AUClast.
  const monitor = await open(page);
  const auclastOf = async (id) => {
    const col = await page.locator("#rs-params th", { hasText: "AUClast" }).evaluate((th) => th.cellIndex);
    return Number((await page.locator("#rs-params tbody tr", { hasText: id }).locator("td").nth(col).textContent()).replace(/,/g, ""));
  };

  await runStandard(page, "results");
  expect(await auclastOf("cohort-03")).toBeGreaterThan(1000);   // with the 265 peak: about 1111

  // Exclude the peak (an interior point) through the app's own route, as the Profiles/Outliers views do.
  const base = baseUrl.replace(/\/$/, "");
  const res = await page.request.post(base + "/api/v1/dataset/exclude", {
    data: { id: "USUBJID", time: "ACTUAL_TIME", point_ids: ["cohort-03"], point_times: [4], source: "manual" }
  });
  expect(res.ok()).toBeTruthy();
  await page.evaluate(() => window.opncaRefreshSchema());   // what the views do after changing exclusions
  await nav(page, "data");
  await expect(page.locator('[data-mapping-role="excluded"]')).toHaveValue("OPNCA_EXCLUDED");
  await runStandard(page, "results");
  // 636.4845 when bridged (325.47 before the fix); the table shows four significant digits.
  expect(await auclastOf("cohort-03")).toBeCloseTo(636.5, 0);
  await healthy(page, monitor, "results with an interior exclusion");

  await runTool(page, "morphometry");
  const gap = await page.locator("#morphometry-summary .stat", { hasText: "exposure gap" }).locator("dd").textContent();
  expect(parseFloat(gap)).toBeLessThan(20);   // the cohort-wide maximum; it was 87.5% before the fix
  await page.locator("#morphometry-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  const row = page.locator("#morphometry-tables tbody tr", { hasText: "AucLast" }).first();
  const observed = Number((await row.locator("td").nth(2).textContent()).replace(/,/g, ""));
  expect(observed).toBeCloseTo(636.5, 0);   // measured from the remaining points, interval bridged (325.5 before)
  await healthy(page, monitor, "morphometry with an interior exclusion");
});

// ---- FIM: compare models -------------------------------------------------

test("fim profile mode: Compare models explains the ranking, filters and groups it, and caps the selection", async ({ page }) => {
  test.setTimeout(180000);
  const monitor = await open(page);
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  const strip = page.locator("#fim-profile-selector .subject-chip");
  await expect(strip).toHaveCount(6);
  await strip.filter({ hasText: "cohort-03" }).click();
  await page.locator("#fim-run").click();
  await expect(page.locator("#fim-result .fim-insight")).toBeVisible({ timeout: 90000 });
  await settle(page);

  // The first tab is the comparison, and it says what matters: the winner is unreliable.
  await expect(page.locator("#fim-tables [role=tab][aria-selected=true]")).toHaveText(/Compare models/);
  const insight = page.locator("#fim-result .fim-insight");
  await expect(insight).toContainText("overparameterized");
  await expect(insight).toContainText(/best well-identified structure is .* \(rank \d+\)/);
  await expect(insight).toContainText("higher on AIC");
  await expect(page.locator("#fim-chart-note")).toContainText("top structure");
  // A subject whose top structure is not well identified is marked in the strip.
  await expect(strip.filter({ hasText: "cohort-03" }).locator(".subject-badge")).toBeVisible();
  await healthy(page, monitor, "compare models, first view");

  const rows = page.locator(".fim-compare-table tbody tr");
  const shown = await rows.count();
  expect(shown).toBeLessThanOrEqual(15);
  const showAll = page.getByRole("button", { name: /^Show all \d+$/ });
  const groupedTotal = Number(/\d+/.exec(await showAll.textContent())[0]);

  // Equivalent structures are grouped, and ungrouping shows more rows.
  await expect(page.locator(".fim-compare-table button", { hasText: /^×\d+$/ }).first()).toBeVisible();
  await page.getByLabel("Group equivalent fits").uncheck();
  const ungroupedTotal = Number(/\d+/.exec(await showAll.textContent())[0]);
  expect(ungroupedTotal).toBeGreaterThan(groupedTotal);
  await page.getByLabel("Group equivalent fits").check();

  // "Well identified only" keeps only well-identified rows.
  await page.getByLabel("Well identified only").check();
  await expect(page.locator(".fim-compare-table tbody tr").first()).toBeVisible();
  const statuses = await page.locator(".fim-compare-table tbody tr td .badge").allTextContents();
  expect(statuses.length).toBeGreaterThan(0);
  expect(new Set(statuses)).toEqual(new Set(["Well identified"]));
  await healthy(page, monitor, "well identified only");
  await page.getByLabel("Well identified only").uncheck();

  // Another criterion re-ranks and is named in the sentence.
  await page.getByLabel("Compare by").selectOption("bic");
  await expect(insight).toContainText("BIC");
  await expect(page.locator(".fim-compare-table tbody tr").first().locator("td").nth(3)).toHaveText("0");

  // At most four models can be marked; the fifth is refused with a message. The models are marked
  // by name, not by row position: where the engine ranks the badly identified candidates (an
  // enterohepatic or saturable structure can fit a single profile almost perfectly) moves with
  // the starting values it is given, and this test is about the overlay, not about that ranking.
  if (await showAll.count()) { await showAll.click(); }
  const markByName = (name) => page.getByRole("checkbox", { name: "Compare " + name, exact: true }).check();
  await markByName("2-Comp Oral / zero-order");
  await markByName("2-Comp Oral / first-order / MM elimination");
  await markByName("2-Comp Oral / saturable absorption");
  // The fourth is the best-ranked row not yet marked, whichever structure that is.
  await page.locator(".fim-compare-table tbody input[type=checkbox]:not(:checked)").first().check();
  await expect(page.locator(".fim-selected .selected-chip")).toHaveCount(4);
  await page.locator(".fim-compare-table tbody input[type=checkbox]:not(:checked)").first().check();
  await expect(page.locator("#status")).toContainText("up to 4 models");
  await expect(page.locator(".fim-selected .selected-chip")).toHaveCount(4);
  // The marked models are drawn on the main plot: the ones within the top-k the engine returned come
  // with it, the others are fitted on demand (exact structure selection).
  const legend = (name) => page.locator("#fim-chart .legendtext", { hasText: name });
  await expect(legend("2-Comp Oral / zero-order")).toBeVisible({ timeout: 30000 });
  await expect(legend("2-Comp Oral / first-order / MM elimination")).toBeVisible({ timeout: 30000 });
  await expect(legend("2-Comp Oral / saturable absorption")).toBeVisible({ timeout: 30000 });
  await expect(page.locator("#fim-chart-note")).toContainText("dotted lines");
  // Their parameter estimates sit side by side, with no placeholder left behind.
  await expect(page.locator(".fim-params table")).toBeVisible();
  await expect(page.locator(".fim-params table")).not.toContainText("fitting");
  await expect(page.locator(".fim-params thead th")).toHaveCount(5);   // parameter + 4 marked models
  await healthy(page, monitor, "overlay of marked models");
  await page.locator(".fim-selected .selected-chip button").first().click();
  await expect(page.locator(".fim-selected .selected-chip")).toHaveCount(3);
  await expect(page.locator("#fim-chart .legendtext", { hasText: "Fitted (" })).toBeVisible();
  await healthy(page, monitor, "selection capped");

  // The raw table and the parameters are still there.
  await page.locator("#fim-tables [role=tab]", { hasText: "All candidates" }).click();
  await expect(page.locator("#fim-tables [role=tabpanel]:visible tbody tr").first()).toBeVisible();

  // Revisiting a fitted subject does not run the engine again.
  let posts = 0;
  page.on("request", (r) => { if (r.url().includes("/api/v1/jobs") && r.method() === "POST") { posts += 1; } });
  await strip.filter({ hasText: "cohort-04" }).click();
  await expect(page.locator("#fim-result .fim-insight")).toBeVisible({ timeout: 90000 });
  await expect(page.locator("#panel-fim button.busy")).toHaveCount(0, { timeout: 90000 });
  expect(posts).toBe(1);
  await strip.filter({ hasText: "cohort-03" }).click();
  await expect(page.locator("#status")).toContainText("already-computed");
  expect(posts).toBe(1);
  await healthy(page, monitor, "revisit from cache");
});

test("fim cohort mode: subject winners are summarised by structure", async ({ page }) => {
  test.setTimeout(240000);
  const monitor = await open(page);
  await runTool(page, "fim");   // cohort is the default mode
  await page.locator("#fim-tables [role=tab]", { hasText: "Subject winners" }).click();
  await expect(page.locator("#fim-tables .js-plotly-plot:visible")).toHaveCount(1);
  await expect(page.locator("#fim-tables [role=tabpanel]:visible tbody tr").first()).toBeVisible();
  await healthy(page, monitor, "subject winners");
});

test("fim and morphometry: excluded points are drawn as crosses, results reach Export, and an all-excluded subject is explained", async ({ page }) => {
  test.setTimeout(240000);
  const monitor = await open(page);
  await runTool(page, "outliers");
  await page.locator("#outliers-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.locator("#ol-points tbody tr", { hasText: "265.056" }).locator("input").check();
  await page.locator("#ol-apply-selection").click();
  await expect(page.locator("#outliers-exclusions")).toContainText("excluded");

  await nav(page, "export");
  await expect(page.locator("#ex-empty")).toBeVisible();
  await expect(page.locator("#ex-adv")).toBeHidden();

  await runTool(page, "morphometry");
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  await page.locator("#fim-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.locator("#fim-run").click();
  await expect(page.locator("#fim-result .fim-insight")).toBeVisible({ timeout: 90000 });
  await settle(page);
  await expect(page.locator("#fim-chart")).toContainText("Excluded (not fitted)");
  await healthy(page, monitor, "fim with an excluded point");

  await nav(page, "export");
  await expect(page.locator("#ex-empty")).toBeHidden();
  await expect(page.locator("#ex-adv")).toBeVisible();
  await expect(page.locator("#ex-adv-list li")).toContainText(["Morphometry: Exposures", "Morphometry: Cohort features", "FIM (profile, cohort-03): Ranked candidates", "FIM (profile, cohort-03): Parameter estimates"]);
  const ranked = await download(page, () => page.locator("#ex-adv-list li", { hasText: "Ranked candidates" }).getByRole("button").click());
  expect(ranked.name).toMatch(/^opnca-fim-ranked-candidates-\d{8}\.csv$/);
  expect(ranked.text.split("\r\n")[0]).toContain("structure");
  expect(ranked.text).not.toMatch(/NaN|undefined/);
  await healthy(page, monitor, "export with advanced results");

  // Excluding every observation of the subject is explained, not reported as "not found".
  const base = baseUrl.replace(/\/$/, "");
  const all = await page.request.post(base + "/api/v1/dataset/exclude", { data: { profiles: ["cohort-03"] } });
  expect(all.ok()).toBeTruthy();
  await page.reload();
  await nav(page, "fim");
  await page.locator("#fim-mode-select").selectOption("profile");
  await page.locator("#fim-profile-selector .subject-chip", { hasText: "cohort-03" }).click();
  await page.locator("#fim-run").click();
  await expect(page.locator("#status")).toContainText("Every observation of cohort-03 is excluded", { timeout: 30000 });
});

test("help: the drawer explains the current view, follows navigation, and stays out of the way while typing", async ({ page }) => {
  const monitor = await open(page);
  const dialog = page.locator("#help-dialog");
  await expect(dialog).toBeHidden();
  await page.keyboard.press("?");
  await expect(dialog).toBeVisible();
  await expect(dialog.locator("h3")).toHaveText("Loading data");
  await healthy(page, monitor, "help open");
  await page.keyboard.press("Escape");
  await expect(dialog).toBeHidden();

  await nav(page, "fim");
  await page.locator("#help-button").click();
  await expect(dialog.locator("h3")).toHaveText("FIM model comparison");
  await page.locator("#help-close").click();
  await expect(dialog).toBeHidden();

  // Typing a question mark in a field is just typing.
  await nav(page, "data");
  // Navigation is asynchronous (it goes through the URL hash) and ends by moving focus to the view's
  // heading. Focus the field only after that, or the view switch takes the focus back, and the "?" is
  // typed with the document, not the field, as its target.
  await expect(page.locator("#panel-data")).toBeVisible();
  await expect(page.locator("#panel-data h2")).toBeFocused();
  await page.locator('[data-mapping-role="id"]').focus();
  await expect(page.locator('[data-mapping-role="id"]')).toBeFocused();
  await page.keyboard.press("?");
  await expect(dialog).toBeHidden();
  await healthy(page, monitor, "help closed");
});

// ---- Grouping views (opnca-r#21, opnca-r#37) ---------------------------------

const GROUPED_CSV = require("fs").readFileSync(require("path").join(__dirname, "..", "..", "..", "inst", "extdata", "grouped_sample.csv"), "utf8");

async function addExtra(page, col) {
  await page.locator("#group-extra-search").fill(col);
  await page.locator('#group-extra-list li[data-col="' + col + '"]').click();
  await settle(page);
}

async function addCombination(page, label, cols) {
  for (const col of cols) {
    await page.locator("#group-combo-pick").selectOption(col);
    await page.locator("#group-combo-add-column").click();
  }
  await page.locator("#group-combo-label").fill(label);
  await page.locator("#group-combo-add").click();
  await settle(page);
}

const viewValues = (page) => page.locator("#rs-group option").evaluateAll((o) => o.map((x) => x.value));
const calculateCalls = (page) => page.evaluate(() => performance.getEntriesByType("resource").filter((e) => e.name.indexOf("/api/v1/analysis/calculate") !== -1).length);

test("grouping views: extra columns, Dose and Route stay independent and combinations are opt-in", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "data");
  await upload(page, "grouped.csv", GROUPED_CSV);
  await expect(page.locator("#dataset-label")).toContainText("108 rows");
  await settle(page);

  // Role columns (id, time, concentration, dose, route) are not offered as additional columns.
  await page.locator("#group-extra-search").focus();
  const offered = await page.locator("#group-extra-list li[data-col]").evaluateAll((li) => li.map((x) => x.getAttribute("data-col")));
  expect(offered.sort()).toEqual(["ARM", "COHORT"]);
  // Nothing is chosen yet: only None, Dose and Route.
  await expect(page.locator("#group-preview")).toContainText("Available: Dose, Route; default: Dose.");

  await addExtra(page, "ARM");
  await addExtra(page, "COHORT");
  await expect(page.locator('#group-extra-chips [data-group-chip="ARM"]')).toBeVisible();
  // Selecting columns declares independent views, never ARM x COHORT or ARM x DOSE.
  await expect(page.locator("#group-preview")).toContainText("Available: Dose, Route, ARM, COHORT; default: Dose.");
  await expect(page.locator("#group-views-list li")).toHaveCount(5);

  // A single column or an empty list is not a combination; a defined one is added once.
  await page.locator("#group-combo-pick").selectOption("ARM");
  await page.locator("#group-combo-add-column").click();
  await expect(page.locator("#group-combo-add")).toBeDisabled();
  await page.locator("#group-combo-pick").selectOption("DOSE");
  await page.locator("#group-combo-add-column").click();
  await page.locator("#group-combo-label").fill("ARM x DOSE");
  await page.locator("#group-combo-add").click();
  await addCombination(page, "COHORT x ROUTE", ["COHORT", "ROUTE"]);
  await addCombination(page, "again", ["ARM", "DOSE"]);
  await expect(page.locator("#group-combo-error")).toContainText("already defined");
  // Remove the pending duplicate columns.
  await page.locator("#group-combo-chips button").first().click();
  await page.locator("#group-combo-chips button").first().click();
  await expect(page.locator("#group-preview")).toContainText("Available: Dose, Route, ARM, COHORT, ARM x DOSE, COHORT x ROUTE; default: Dose.");
  await page.locator("#group-default").selectOption({ label: "ARM x DOSE" });
  await expect(page.locator("#group-preview")).toContainText("default: ARM x DOSE.");
  await healthy(page, monitor, "views declared");

  // The generated call groups once by the union and summarises each view.
  await nav(page, "codegen");
  await expect(page.locator("#codegen-output")).toContainText('group_by = c("DOSE", "ROUTE", "ARM", "COHORT")');
  await expect(page.locator("#codegen-output")).toContainText('summary(fit, by = c("ARM", "DOSE"))');
  await expect(page.locator("#codegen-output")).toContainText('"COHORT x ROUTE" = summary(fit, by = c("COHORT", "ROUTE"))');
  await runStandard(page, "results");
  const calls = await calculateCalls(page);

  // The Results selector lists every view and honours the default.
  expect(await viewValues(page)).toEqual(["none", "dose", "route", "col:ARM", "col:COHORT", "combo:ARM+DOSE", "combo:COHORT+ROUTE"]);
  await expect(page.locator("#rs-group")).toHaveValue("combo:ARM+DOSE");
  for (const col of ["ARM", "DOSE"]) {
    await expect(page.locator("#rs-params th", { hasText: new RegExp("^" + col + "$") })).toHaveCount(1);
  }
  await healthy(page, monitor, "default combination");

  // Dose is still its own view, and ARM does not mean ARM x DOSE.
  await page.locator("#rs-group").selectOption("dose");
  await page.locator("#rs-tab-summary").click();
  const cmax = page.locator("#rs-summary tbody tr", { hasText: "Cmax" });
  expect(await cmax.locator("td:nth-child(2)").allTextContents()).toEqual(["10", "20", "40"]);
  await page.locator("#rs-group").selectOption("col:ARM");
  await expect(page.locator("#rs-summary th", { hasText: /^DOSE$/ })).toHaveCount(0);
  expect(await cmax.locator("td:nth-child(2)").allTextContents()).toEqual(["A", "B"]);
  await page.locator("#rs-group").selectOption("combo:ARM+DOSE");
  const profiles = await cmax.locator("td:nth-child(5)").allTextContents();
  expect(profiles.length).toBeGreaterThan(4);
  await page.locator("#rs-group").selectOption("none");
  await expect(cmax).toHaveCount(1);

  // Switching views never ran the analysis again and never marked it out of date.
  expect(await calculateCalls(page)).toBe(calls);
  await expect(page.locator("#rs-notes .banner-warn", { hasText: "out of date" })).toHaveCount(0);
  await healthy(page, monitor, "views switched");

  // Plots and boxplots follow the selected view.
  await page.locator("#rs-group").selectOption("col:COHORT");
  await page.locator("#rs-tab-profiles").click();
  await page.locator('[data-plot="mean"]').click();
  await page.locator("#rs-mean-time-basis").selectOption("actual");
  await expect(page.locator("#rs-profile-chart .legend .traces")).toHaveCount(2);
  await page.locator("#rs-tab-boxplots").click();
  await healthy(page, monitor, "grouped boxplots");
  await expect(page.locator("#rs-code")).toContainText('summary(fit, by = "COHORT")');

  // Exports: every table keeps all labels; the summary names its view.
  await nav(page, "export");
  const long = await download(page, () => page.locator("#ex-long").click());
  expect(long.text.split(/\r?\n/)[0]).toBe("profile_id,DOSE,ROUTE,ARM,COHORT,metric,value,unit,status");
  const summary = await download(page, () => page.locator("#ex-summary").click());
  expect(summary.name).toMatch(/^opnca-summary-by-cohort-\d+\.csv$/);
  expect(summary.text.split(/\r?\n/)[0]).toMatch(/^grouping,COHORT,metric,estimand,/);
  expect(summary.text.split(/\r?\n/)[1]).toMatch(/^COHORT,/);
  await expect(page.locator("#ex-facts")).toContainText("COHORT (2 groups); calculated by DOSE, ROUTE, ARM, COHORT");
  await healthy(page, monitor, "grouped exports");
});

test("grouping views: choices persist for the dataset and a legacy tuple becomes one explicit combination", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "data");
  await upload(page, "grouped.csv", GROUPED_CSV);
  await expect(page.locator("#dataset-label")).toContainText("108 rows");
  await settle(page);
  await addExtra(page, "ARM");
  // A redraw of the builder (as when the data checks return) keeps the column chosen in the list.
  await page.locator("#group-combo-pick").selectOption("ARM");
  await page.locator("#group-default").selectOption({ label: "None" });
  await expect(page.locator("#group-combo-pick")).toHaveValue("ARM");
  await addCombination(page, "ARM x DOSE", ["ARM", "DOSE"]);
  await page.locator("#group-default").selectOption({ label: "ARM x DOSE" });
  const key = await page.evaluate(() => window.opncaMappingStorageKey());
  const saved = await page.evaluate((k) => JSON.parse(window.localStorage.getItem(k)), key);
  expect(saved.grouping).toEqual({ v: 1, columns: ["ARM"], combinations: [{ label: "ARM x DOSE", columns: ["ARM", "DOSE"] }], default_view: "combo:ARM+DOSE" });

  await page.reload();
  await expect(page.locator("#preview-card")).toBeVisible();
  await settle(page);
  await expect(page.locator("#group-preview")).toContainText("Available: Dose, Route, ARM, ARM x DOSE; default: ARM x DOSE.");

  // An older saved mapping held one full tuple: it opens as extras plus one explicit combination.
  await page.evaluate(([k, m]) => { window.localStorage.setItem(k, JSON.stringify(m)); }, [key, { id: "USUBJID", time: "ACTUAL_TIME", concentration: "CONC", dose: "DOSE", route: "ROUTE", group_by: ["COHORT", "ARM", "DOSE"] }]);
  await page.reload();
  await expect(page.locator("#preview-card")).toBeVisible();
  await settle(page);
  await expect(page.locator("#group-notices")).toContainText("were converted");
  await expect(page.locator("#group-preview")).toContainText("COHORT × ARM × DOSE; default: COHORT × ARM × DOSE.");
  await expect(page.locator('#group-extra-chips [data-group-chip="DOSE"]')).toHaveCount(0);

  // Mapping a column to a role removes it from the extras, with an explanation.
  await page.locator('#mapping-form select[data-mapping-role="excluded"]').selectOption("COHORT");
  await expect(page.locator("#group-notices")).toContainText("COHORT is now mapped to an analysis role");
  await healthy(page, monitor, "legacy migrated");
});

test("grouping views: a value that changes within a profile blocks the analysis, and a varying Dose disables only its views", async ({ page }) => {
  const monitor = await open(page);
  await nav(page, "data");
  const lines = GROUPED_CSV.split("\n");
  lines[2] = lines[2].replace(/,A$/, ",B"); // S01's second row
  await upload(page, "grouped-bad.csv", lines.join("\n"));
  await settle(page);
  await addExtra(page, "ARM");
  await expect(page.locator("#qc-list")).toContainText("Grouping column 'ARM' changes within 1 profile(s): S01");
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeDisabled();
  await healthy(page, monitor, "inconsistent grouping blocked");

  // A Dose that changes within a profile makes the Dose view unavailable; the analysis still runs.
  await nav(page, "data");
  const doseLines = GROUPED_CSV.split("\n");
  doseLines[2] = doseLines[2].replace(/,10,/, ",99,"); // S01's second row
  await upload(page, "grouped-dose.csv", doseLines.join("\n"));
  await settle(page);
  await expect(page.locator('#group-views-list li[data-view="dose"]')).toHaveAttribute("data-status", "disabled");
  await expect(page.locator('#group-views-list li[data-view="dose"]')).toContainText("changes within 1 profile(s)");
  await expect(page.locator("#group-preview")).toContainText("default: None.");
  await runStandard(page, "results");
  await expect(page.locator('#rs-group option[value="dose"]')).toHaveAttribute("disabled", "");
  await expect(page.locator("#rs-group-note")).toContainText("changes within");
  await healthy(page, monitor, "dose view unavailable");
});
