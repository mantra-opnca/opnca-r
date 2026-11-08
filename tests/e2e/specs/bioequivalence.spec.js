// The bioequivalence view (opnca-r#33).
const { test, expect } = require("@playwright/test");
const { spawnSync } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

test.describe.configure({ mode: "serial" });

let app;
test.beforeAll(async () => { app = await startApp(); });
test.afterAll(() => { stopApp(app.process); });

const rscript = process.env.RSCRIPT_PATH || "Rscript";
function runR(code) {
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-be-")), "snippet.R");
  fs.writeFileSync(file, code);
  return spawnSync(rscript, ["--vanilla", file], { encoding: "utf8", timeout: 120000 });
}

// The settings groups start collapsed; open them as a user would.
async function openSettings(page) {
  await page.locator("#be-form details").evaluateAll((all) => all.forEach((d) => { d.open = true; }));
}

async function openDemo(page) {
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  await page.locator('[data-demo="be_2x2_sample.csv"]').click();
  await expect(page.locator("#view-title")).toHaveText("Bioequivalence");
  // The study design is read from the data after the columns are mapped.
  await expect(page.locator("#be-layout")).toContainText("6 subjects");
  return monitor;
}

// Eight subjects in parallel groups (one period each): four on the reference, four on the test.
function parallelCsv() {
  const rows = ["USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,PERIOD,TREATMENT"];
  const times = [0, 1, 2, 4, 8, 12];
  const profile = [0, 8, 10, 7, 3.5, 1.5];
  for (let s = 1; s <= 8; s++) {
    const trt = s <= 4 ? "R" : "T";
    const scale = 1 + 0.06 * Math.sin(s * 2.3) + (trt === "T" ? 0.03 : 0);
    times.forEach((t, i) => rows.push(["p-" + s, t, (profile[i] * scale).toFixed(3), 50, "extravascular", 1, trt].join(",")));
  }
  return rows.join("\n") + "\n";
}

test("the demo opens the view with its columns prefilled and the design read from the data", async ({ page }) => {
  await openDemo(page);
  await expect(page.locator('#be-form select[name="period"]')).toHaveValue("PERIOD");
  await expect(page.locator('#be-form select[name="treatment"]')).toHaveValue("TREATMENT");
  await expect(page.locator('#be-form select[name="id"]')).toHaveValue("USUBJID");
  await expect(page.locator("#be-layout")).toContainText("12 profiles");
  await expect(page.locator("#be-layout")).toContainText("R > T (3 subjects)");
  await expect(page.locator("#be-layout")).toContainText("T > R (3 subjects)");
  await expect(page.locator("#be-layout")).toContainText("fits the 2x2 design");
  await expect(page.locator('#be-form select[name="design"]')).toHaveValue("2x2");
  await expect(page.locator("#be-code-output")).toContainText("opnca_bioequivalence(");
  await expect(page.locator("#be-code-output")).toContainText("be_2x2_sample");
  await expect(page.locator("#be-code-output")).not.toContainText("alpha");
  await expect(page.locator("#be-code-output")).not.toContainText("design =");
});

test("a run shows the decision of each metric, the interval against the limits and the tables", async ({ page }) => {
  const monitor = await openDemo(page);
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();

  const auc = page.locator("#be-decisions .dp-decision").nth(0);
  const cmax = page.locator("#be-decisions .dp-decision").nth(1);
  await expect(auc.locator("h4")).toHaveText("AUClast: T versus R");
  await expect(cmax.locator("h4")).toHaveText("Cmax: T versus R");
  await expect(auc).toContainText("90% confidence interval");
  await expect(auc).toContainText("0.8 to 1.25");
  await expect(auc).toContainText("Bioequivalent");
  await expect(auc).not.toContainText("Bioequivalence not shown");
  await expect(auc).toHaveClass(/dp-pass/);
  await expect(auc).toContainText("0.9661");
  await expect(cmax).toContainText("0.9696");
  // The 2x2 design with the tensor engine has a real TOST p-value.
  await expect(auc).toContainText("0.0307");
  await expect(auc).toContainText("Difference from zero");

  await expect(page.locator("#be-summary-line")).toContainText("6 subjects");
  await expect(page.locator("#be-summary-line")).toContainText("the 2x2 design");
  await expect(page.locator("#be-chart-forest .main-svg").first()).toBeVisible();
  await expect(page.locator("#be-chart-forest")).toContainText("AUClast, T/R");
  await expect(page.locator("#be-chart-forest")).toContainText("Geometric mean ratio");

  await expect(page.locator('#be-tables [role="tab"]')).toHaveCount(1);
  const panel = page.locator('#be-tables [role="tabpanel"]:not([hidden])');
  await expect(panel.locator("table tbody tr")).toHaveCount(2);
  await expect(panel).toContainText("p_value_tost");
  await expect(panel).toContainText("is_be_regulatory");

  // Published for the Export view.
  await page.locator('.tab-button[data-tab="export"]').click();
  await expect(page.locator("#ex-adv-list")).toContainText("Bioequivalence");

  await settle(page);
  expect((await checkInvariants(page, monitor, {})).problems).toEqual([]);
});

test("non-default settings change the generated call and what is shown", async ({ page }) => {
  await openDemo(page);
  await openSettings(page);
  await page.locator('#be-form input[name="alpha"]').fill("0.1");
  await page.locator('#be-form input[name="lower_limit"]').fill("0.9");
  await page.locator('#be-form select[name="integration"]').selectOption("linear");
  await page.locator('#be-form input[name="joint"]').check();
  await page.locator('#be-form input[name="bootstrap"]').check();
  await page.locator('#be-form input[name="bootstrap_replicates"]').fill("200");
  await page.locator('#be-form input[name="sensitivity"]').check();
  const code = page.locator("#be-code-output");
  await expect(code).toContainText("alpha = 0.1");
  await expect(code).toContainText("lower_limit = 0.9");
  await expect(code).toContainText('integration = "linear"');
  await expect(code).toContainText("joint = TRUE");
  await expect(code).toContainText("bootstrap = TRUE");
  await expect(code).toContainText("bootstrap_replicates = 200L");
  await expect(code).toContainText("sensitivity = TRUE");
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();
  await expect(page.locator("#be-decisions .dp-decision").nth(0)).toContainText("80% confidence interval");
  await expect(page.locator("#be-decisions .dp-decision").nth(0)).toContainText("0.9 to 1.25");
  await expect(page.locator("#be-extra")).toContainText("Joint test of AUClast and Cmax");
  await expect(page.locator("#be-extra")).toContainText("Wild bootstrap interval");
  await expect(page.locator("#be-extra")).toContainText("Replicates: 200");
  await expect(page.locator("#be-chart-forest")).toContainText("bootstrap");
  await expect(page.locator("#be-notes")).toContainText("always evaluates AUClast and Cmax");
  await expect(page.locator('#be-tables [role="tab"]')).toHaveCount(4);
  await page.locator('#be-tables [role="tab"]', { hasText: "Sensitivity" }).click();
  await expect(page.locator('#be-tables [role="tabpanel"]:not([hidden])')).toContainText("leverage_score");
});

test("conditional groups take the width of the form instead of a narrow column", async ({ page }) => {
  // `.cond-field` is sized for one small field; a whole conditional fieldset (the custom design
  // builder, the joint test, the bootstrap group) once inherited its 20rem cap and sat in a column
  // a third of the form wide with its contents stacked.
  for (const viewport of [{ width: 1280, height: 900 }, { width: 390, height: 800 }]) {
    await page.setViewportSize(viewport);
    await openDemo(page);
    await openSettings(page);
    await page.locator('#be-form select[name="design"]').selectOption("custom");
    const widths = await page.evaluate(() => {
      const form = document.getElementById("be-form").getBoundingClientRect().width;
      const group = (el) => el.getBoundingClientRect().width;
      const groups = Array.from(document.querySelectorAll("#be-form fieldset.cond-field"));
      return { form, groups: groups.map((g) => ({ legend: g.querySelector("legend").textContent, width: group(g), parent: g.parentElement.getBoundingClientRect().width })) };
    });
    expect(widths.groups.length).toBe(3);
    for (const g of widths.groups) {
      // as wide as the card that holds it (less its own padding), and never the 20rem (320px) cap
      expect(g.width, g.legend + " at " + viewport.width).toBeGreaterThan(g.parent * 0.9 - 40);
      if (viewport.width > 600) { expect(g.width, g.legend).toBeGreaterThan(400); }
    }
    // the groups stay inside the viewport at the narrow width
    const beyond = await page.evaluate(() => {
      const vw = document.documentElement.clientWidth;
      return Array.from(document.querySelectorAll("#be-form fieldset.cond-field")).filter((g) => g.getBoundingClientRect().right > vw + 1).length;
    });
    expect(beyond).toBe(0);
  }
});

test("a design that does not fit the data is refused at the field, and unavailable options are explained", async ({ page }) => {
  await openDemo(page);
  let posts = 0;
  page.on("request", (r) => { if (r.method() === "POST" && /analysis\/bioequivalence$/.test(r.url())) { posts += 1; } });
  await page.locator('#be-form select[name="design"]').selectOption("parallel");
  // The bootstrap and the sensitivity analysis are for the 2x2 design only.
  await expect(page.locator('#be-form input[name="bootstrap"]')).toBeDisabled();
  await expect(page.locator('#be-form input[name="sensitivity"]')).toBeDisabled();
  await expect(page.locator('#be-form input[name="joint"]')).toBeEnabled();
  await page.locator("#be-run").click();
  await expect(page.locator("#be-form [data-error-summary]")).toContainText("Subjects have up to 2 periods");
  await expect(page.locator('#be-form select[name="design"]')).toHaveAttribute("aria-invalid", "true");
  await expect(page.locator("#status")).toContainText("Fix the highlighted settings");
  expect(posts).toBe(0);
  await expect(page.locator("#be-result")).toBeHidden();

  await page.locator('#be-form select[name="design"]').selectOption("2x2");
  await openSettings(page);
  await page.locator('#be-form input[name="lower_limit"]').fill("1.3");
  await page.locator('#be-form input[name="upper_limit"]').fill("1.1");
  await page.locator("#be-run").click();
  await expect(page.locator("#be-form [data-error-summary]")).toContainText("The upper limit must be above the lower limit");
  await expect(page.locator('#be-form input[name="upper_limit"]')).toHaveValue("1.1");
  expect(posts).toBe(0);
});

test("a custom design is drafted from the data, edited, and analysed", async ({ page }) => {
  await openDemo(page);
  await page.locator('#be-form select[name="design"]').selectOption("custom");
  await openSettings(page);
  // Drafted from the orders of treatments found in the data.
  const rows = page.locator("#be-sequences .be-seq-row");
  await expect(rows).toHaveCount(2);
  await expect(rows.nth(0).locator('input[name="seq_name"]')).toHaveValue("RT");
  await expect(rows.nth(0).locator('input[name="seq_treatments"]')).toHaveValue("R, T");
  await expect(rows.nth(0)).toContainText("3 subjects follow this order");
  await expect(page.locator('#be-form select[name="design_reference"]')).toHaveValue("R");
  await expect(page.locator("#be-design-check")).toContainText("matches a sequence");
  // The joint test, the bootstrap and the sensitivity analysis are not available for it.
  await expect(page.locator('#be-form input[name="joint"]')).toBeDisabled();
  await expect(page.locator('#be-form input[name="bootstrap"]')).toBeDisabled();
  await expect(page.locator("#be-code-output")).toContainText("writeLines(c(");
  await expect(page.locator("#be-code-output")).toContainText('design_file = design_file');
  await expect(page.locator("#be-code-output")).toContainText('{name: \\"RT\\", treatments: [\\"R\\", \\"T\\"]}');

  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();
  await expect(page.locator("#be-summary-line")).toContainText('custom design "Inferred design"');
  await expect(page.locator("#be-decisions .dp-decision").nth(0)).toContainText("Bioequivalent");
  await expect(page.locator("#be-decisions .dp-decision").nth(0)).not.toContainText("not available");
  await page.locator('#be-tables [role="tab"]', { hasText: "Design file" }).click();
  await expect(page.locator('#be-tables [role="tabpanel"]:not([hidden])')).toContainText('reference_treatment: "R"');

  // Renaming the design is a change to the settings.
  await page.locator('#be-form input[name="design_name"]').fill("My crossover");
  await expect(page.locator("#be-stale")).toContainText("settings changed");

  // Removing a sequence leaves subjects that match none: refused at the form, nothing is sent.
  let posts = 0;
  page.on("request", (r) => { if (r.method() === "POST" && /analysis\/bioequivalence$/.test(r.url())) { posts += 1; } });
  await rows.nth(1).getByRole("button", { name: /Remove/ }).click();
  await expect(rows).toHaveCount(1);
  await page.locator("#be-run").click();
  await expect(page.locator("#be-form [data-error-summary]")).toContainText("matches no sequence");
  expect(posts).toBe(0);
  // Resetting restores the draft read from the data.
  await page.locator("#be-reset-design").click();
  await expect(rows).toHaveCount(2);
  await expect(page.locator('#be-form input[name="design_name"]')).toHaveValue("Inferred design");
});

test("a value the core does not compute is shown as not available, with the reason", async ({ page }) => {
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  await page.locator('.tab-button[data-tab="data"]').click();
  await page.locator("#upload-input").setInputFiles({ name: "parallel.csv", mimeType: "text/csv", buffer: Buffer.from(parallelCsv(), "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await page.locator('.tab-button[data-tab="bioequivalence"]').click();
  await expect(page.locator("#be-layout")).toContainText("8 subjects");
  await expect(page.locator("#be-layout")).toContainText("fits the parallel design");
  await expect(page.locator('#be-form select[name="design"]')).toHaveValue("parallel");
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();
  const card = page.locator("#be-decisions .dp-decision").nth(0);
  await expect(card).toContainText("TOST p-value");
  await expect(card).toContainText("not available");
  await expect(card).toContainText("does not compute a TOST p-value");
  await expect(page.locator("#be-notes")).toContainText("Not available, p_value_tost");
  await expect(page.locator('#be-tables [role="tabpanel"]:not([hidden])')).toContainText("not available");
  await settle(page);
  expect((await checkInvariants(page, monitor, {})).problems).toEqual([]);
});

test("results go stale when settings or the data change, and every control has a name", async ({ page }) => {
  await openDemo(page);
  await openSettings(page);
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();
  await expect(page.locator("#be-stale")).toBeHidden();
  await page.locator('#be-form input[name="alpha"]').fill("0.1");
  await expect(page.locator("#be-stale")).toContainText("settings changed");
  await page.locator("#be-run").click();
  await expect(page.locator("#be-stale")).toBeHidden();

  const unnamed = await page.locator("#be-form select, #be-form input").evaluateAll((els) =>
    els.filter((e) => !(e.labels && e.labels.length) && !e.getAttribute("aria-label")).length);
  expect(unnamed).toBe(0);

  await page.locator('.tab-button[data-tab="data"]').click();
  await page.locator('[data-demo="theoph_sample.csv"]').click();
  await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample/);
  await page.locator('.tab-button[data-tab="bioequivalence"]').click();
  await expect(page.locator("#be-result")).toBeHidden();
  await expect(page.locator("#be-empty")).toBeVisible();
});

test("the generated code runs in R and reproduces the result, for a built-in and a custom design", async ({ page }) => {
  test.setTimeout(240000);
  await openDemo(page);
  await openSettings(page);
  // Non-default settings, so the code carries arguments.
  await page.locator('#be-form input[name="alpha"]').fill("0.1");
  await page.locator('#be-form select[name="integration"]').selectOption("linear");
  await page.locator('#be-form input[name="joint"]').check();
  await page.locator("#be-run").click();
  await expect(page.locator("#be-result")).toBeVisible();
  const shown = {};
  const cards = page.locator("#be-decisions .dp-decision");
  await expect(cards).toHaveCount(2);
  const built = await page.locator("#be-code-output").textContent();
  const tail = 'cat(sprintf("%s=%.8g", be$summaries$metric, be$summaries$gmr), sep = "\\n")\n' +
    'cat(sprintf("ci_lower=%.8g", be$summaries$ci_lower[1]), "\\n")\ncat(sprintf("joint=%s", be$joint$joint_passed), "\\n")\n';
  const ran = runR("library(opnca)\n" + built + "\n" + tail);
  expect(ran.status, ran.stderr).toBe(0);
  ran.stdout.split("\n").filter((l) => l.includes("=")).forEach((l) => { const [k, v] = l.split("="); shown[k] = v.trim(); });
  const api = await page.request.post(app.url.replace(/\/$/, "") + "/api/v1/analysis/bioequivalence", {
    data: { alpha: 0.1, integration: "linear", joint: true }
  });
  const fromApp = (await api.json()).data;
  expect(Number(shown.auclast)).toBeCloseTo(fromApp.summaries[0].gmr, 6);
  expect(Number(shown.cmax)).toBeCloseTo(fromApp.summaries[1].gmr, 6);
  expect(Number(shown.ci_lower)).toBeCloseTo(fromApp.summaries[0].ci_lower, 6);
  expect(shown.joint).toBe(String(fromApp.joint.joint_passed).toUpperCase());

  // The custom design: the code writes the design file itself.
  await page.locator('#be-form input[name="joint"]').uncheck();
  await page.locator('#be-form select[name="design"]').selectOption("custom");
  const custom = await page.locator("#be-code-output").textContent();
  expect(custom).toContain("writeLines(c(");
  const ranCustom = runR("library(opnca)\n" + custom + "\n" + 'cat(sprintf("%s=%.8g", be$summaries$metric, be$summaries$gmr), sep = "\\n")\n');
  expect(ranCustom.status, ranCustom.stderr).toBe(0);
  const got = {};
  ranCustom.stdout.split("\n").filter((l) => l.includes("=")).forEach((l) => { const [k, v] = l.split("="); got[k] = Number(v); });
  await page.locator("#be-run").click();
  await expect(page.locator("#be-summary-line")).toContainText("custom design");
  expect(got.auclast).toBeCloseTo(Number(shown.auclast), 5);
});
