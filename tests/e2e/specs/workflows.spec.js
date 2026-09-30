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
const { EDGE_FILES, good } = require("../helpers/fixtures");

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
  await page.locator('[data-mapping-role="route"]').selectOption("");
  await page.locator("#theme-toggle").click(); // auto -> light
  await page.locator("#theme-toggle").click(); // light -> dark
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.reload();
  await expect(page.locator("#preview-card")).toBeVisible();
  await expect(page.locator('[data-mapping-role="route"]')).toHaveValue("");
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
  const tier1 = page.getByRole("button", { name: /Exclude Tier 1 triggers/ });
  const haveRule = await tier1.isEnabled();
  if (haveRule) {
    await tier1.click();
    await expect(page.locator("#outliers-apply-status")).toContainText("rule: tier 1");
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
  expect(code).toMatch(/^fit <- opnca\(/);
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
