// The optional observation roles and BLQ rules (opnca-r#29).
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");

test.describe.configure({ mode: "serial" });

const rscript = process.env.RSCRIPT_PATH || "Rscript";
let app;

test.beforeAll(async () => { app = await startApp(); });
test.afterAll(() => { stopApp(app.process); });

// Four oral profiles; samples under the LLOQ of 3 are flagged BLQ.
function blqCsv() {
  const times = [0, 0.5, 1, 2, 4, 8, 12, 24, 36];
  const rows = ["USUBJID,ACTUAL_TIME,CONC,DOSE,ROUTE,LLOQ,BLQ,NOMINAL_TIME"];
  for (let s = 1; s <= 4; s++) {
    const k = 0.12 + 0.02 * s;
    times.forEach((t) => {
      const c = t === 0 ? 0 : 80 * (Math.exp(-k * t) - Math.exp(-1.4 * t));
      rows.push(["S" + s, t + 0.05 * s * (t > 0), c.toFixed(4), 100, "extravascular", 3, c < 3 ? "TRUE" : "FALSE", t].join(","));
    });
  }
  return rows.join("\n") + "\n";
}

const nav = (page, view) => page.locator('.tab-button[data-tab="' + view + '"]').click();

async function uploadBlq(page) {
  const monitor = attachMonitor(page);
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  await page.locator("#upload-input").setInputFiles({ name: "blq.csv", mimeType: "text/csv", buffer: Buffer.from(blqCsv(), "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  return monitor;
}

test("conventional LLOQ, BLQ and nominal-time columns are adopted and reach the generated call", async ({ page }) => {
  const monitor = await uploadBlq(page);
  await expect(page.locator('[data-mapping-role="lloq"]')).toHaveValue("LLOQ");
  await expect(page.locator('[data-mapping-role="blq"]')).toHaveValue("BLQ");
  await expect(page.locator('[data-mapping-role="nominal_time"]')).toHaveValue("NOMINAL_TIME");
  await nav(page, "codegen");
  await expect(page.locator("#an-blq-rules")).toBeVisible();
  const code = await page.locator("#codegen-output").textContent();
  for (const line of ['nominal_time = "NOMINAL_TIME"', 'lloq = "LLOQ"', 'blq = "BLQ"', 'blq_predose = "zero"', 'blq_postdose = "exclude"', 'blq_terminal = "exclude"']) {
    expect(code).toContain(line);
  }
  await settle(page);
  expect((await checkInvariants(page, monitor, {})).problems).toEqual([]);
});

test("the generated script reproduces the app's parameters with BLQ handling and a non-default rule", async ({ page }) => {
  test.setTimeout(240000);
  await uploadBlq(page);
  await nav(page, "codegen");
  await page.locator('[data-preset="standard"]').click();
  await page.locator('select[name="blq_terminal"]').selectOption("half-lloq");
  await expect(page.locator("#codegen-output")).toContainText('blq_terminal = "half-lloq"');
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
  const { code, expected } = await page.evaluate(() => {
    const out = {};
    window.opncaResults.rows.filter((r) => r.estimand === "observed_only").forEach((r) => { out[r.profile_id + "|" + r.metric] = r.value; });
    return { code: window.opncaResults.code, expected: out };
  });
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "opnca-blq-"));
  fs.writeFileSync(path.join(dir, "your_data.csv"), blqCsv());
  const tail = [
    "res <- as.data.frame(fit)",
    'res <- res[res$estimand == "observed_only", ]',
    'cat(sprintf("%s|%s=%.10g", res$profile_id, res$metric, res$value), sep = "\\n")'
  ].join("\n");
  fs.writeFileSync(path.join(dir, "s.R"), "library(opnca)\n" + code + "\n" + tail + "\n");
  const ran = spawnSync(rscript, ["--vanilla", "s.R"], { cwd: dir, encoding: "utf8", timeout: 120000 });
  expect(ran.status, ran.stderr).toBe(0);
  const got = {};
  ran.stdout.split("\n").filter((l) => l.includes("=")).forEach((l) => { const [k, v] = l.split("="); got[k] = Number(v); });
  expect(Object.keys(expected).filter((k) => !(k in got))).toEqual([]);
  let compared = 0;
  for (const key of Object.keys(expected)) {
    const want = expected[key];
    if (want === null || want === undefined || Number.isNaN(got[key])) { continue; }
    compared += 1;
    expect(Math.abs(got[key] - want), key).toBeLessThan(1e-4 + 1e-4 * Math.abs(want));
  }
  expect(compared).toBeGreaterThan(10);

  // The record lists every mapped role and the rules.
  await nav(page, "export");
  const [file] = await Promise.all([page.waitForEvent("download"), page.locator("#ex-record").click()]);
  const rec = JSON.parse(fs.readFileSync(await file.path(), "utf8"));
  expect(rec.mapping.lloq).toBe("LLOQ");
  expect(rec.mapping.blq).toBe("BLQ");
  expect(rec.mapping.nominal_time).toBe("NOMINAL_TIME");
  expect(rec.settings.blq_rules).toEqual({ blq_predose: "zero", blq_postdose: "exclude", blq_terminal: "half-lloq" });
});

test("with the roles unmapped the call is unchanged and the rules are hidden", async ({ page }) => {
  await uploadBlq(page);
  await page.locator("#mapping-more > summary").click();
  for (const role of ["lloq", "blq", "nominal_time"]) {
    await page.locator('[data-mapping-role="' + role + '"]').selectOption("");
  }
  await nav(page, "codegen");
  await expect(page.locator("#an-blq-rules")).toBeHidden();
  const code = await page.locator("#codegen-output").textContent();
  expect(code).not.toMatch(/lloq|blq_|nominal_time/);
});

test("an ambiguous convention match is not adopted", async ({ page }) => {
  await page.goto(app.url);
  await expect(page.locator("#preview-card")).toBeVisible();
  const csv = blqCsv().replace("LLOQ,BLQ,NOMINAL_TIME", "LLOQ,BLQ,NTIM").split("\n")
    .map((l, i) => (l ? l + (i === 0 ? ",BLQFL" : ",FALSE") : l)).join("\n");
  await page.locator("#upload-input").setInputFiles({ name: "two.csv", mimeType: "text/csv", buffer: Buffer.from(csv, "utf8") });
  await expect(page.locator("#dataset-label")).toHaveText(/uploaded file/);
  await expect(page.locator('[data-mapping-role="blq"]')).toHaveValue("");
  await expect(page.locator('[data-mapping-role="nominal_time"]')).toHaveValue("NTIM");
});

test("a tau column mapped on the Data view replaces the constant", async ({ page }) => {
  await uploadBlq(page);
  await page.locator("#mapping-more > summary").click();
  await page.locator('[data-mapping-role="tau"]').selectOption("DOSE");
  await nav(page, "codegen");
  await expect(page.locator("#an-tau")).toBeDisabled();
  await expect(page.locator("#an-tau-column")).toContainText("DOSE");
  await expect(page.locator("#codegen-output")).toContainText('tau = "DOSE"');
});
