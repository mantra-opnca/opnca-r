// Generated R code reads the real relative input path of a file-backed
// session (opnca-r#27).
const fs = require("fs");
const os = require("os");
const path = require("path");
const { spawnSync } = require("child_process");
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const rscript = process.env.RSCRIPT_PATH || "Rscript";
const runDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-run-")));
const READ_LINE = 'df <- read.csv("input/analysis.csv", stringsAsFactors = FALSE)';
let server;

test.beforeAll(async () => {
  server = await startServe({
    prelude: [
      "run <- " + JSON.stringify(runDir),
      'dir.create(file.path(run, "input"))',
      'file.copy(system.file("extdata", "cohort_sample.csv", package = "opnca"), file.path(run, "input", "analysis.csv"))'
    ].join("\n"),
    args: 'data_path = file.path(run, "input", "analysis.csv"), output_dir = run'
  });
});

test.afterAll(async () => {
  await stopServe(server);
});

async function nav(page, view) {
  await page.locator('.tab-button[data-tab="' + view + '"]').click();
}

test("every code block reads the input by its path relative to the run folder", async ({ page }) => {
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/file: analysis\.csv/);
  const blocks = { codegen: "#codegen-output", morphometry: "#morphometry-code-output", fim: "#fim-code-output", outliers: "#outliers-code-output" };
  for (const [view, sel] of Object.entries(blocks)) {
    await nav(page, view);
    const code = await page.locator(sel).textContent();
    expect(code, view).toContain(READ_LINE);
    expect(code, view).toContain('stopifnot(unname(tools::md5sum("input/analysis.csv")) == "');
    expect(code, view).not.toContain("your_data.csv");
    expect(code, view).not.toContain(runDir);
  }
  const meta = await page.evaluate(async () => JSON.stringify(await window.opncaApi.getJson("/api/v1/meta")));
  expect(meta).not.toContain(runDir);
  expect(JSON.parse(meta).source.relpath).toBe("input/analysis.csv");
});

test("the Analyze code and the exported script replay from the run folder", async ({ page }) => {
  test.setTimeout(240000);
  await page.goto(server.url);
  await expect(page.locator("#dataset-label")).toHaveText(/file: analysis\.csv/);
  await nav(page, "codegen");
  await expect(page.locator("#codegen-preview")).toBeEnabled();
  await page.locator("#codegen-preview").click();
  await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });

  const expected = await page.evaluate(() => {
    const out = {};
    window.opncaResults.rows.filter((r) => r.estimand === "observed_only").forEach((r) => { out[r.profile_id + "|" + r.metric] = r.value; });
    return out;
  });
  const code = await page.evaluate(() => window.opncaResults.code);
  expect(code).toContain(READ_LINE);
  const tail = [
    "res <- as.data.frame(fit)",
    'res <- res[res$estimand == "observed_only", ]',
    'cat(sprintf("%s|%s=%.10g", res$profile_id, res$metric, res$value), sep = "\\n")'
  ].join("\n");
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-snippet-")), "snippet.R");
  fs.writeFileSync(file, "library(opnca)\n" + code + "\n" + tail + "\n");
  const ran = spawnSync(rscript, ["--vanilla", file], { cwd: runDir, encoding: "utf8", timeout: 120000 });
  expect(ran.status, ran.stderr).toBe(0);
  const got = {};
  ran.stdout.split("\n").filter((l) => l.includes("=")).forEach((l) => {
    const [k, v] = l.split("=");
    got[k] = Number(v);
  });
  expect(Object.keys(expected).filter((k) => !(k in got))).toEqual([]);
  for (const key of Object.keys(expected)) {
    const want = expected[key];
    if (want === null || want === undefined || Number.isNaN(got[key])) { continue; }
    expect(Math.abs(got[key] - want), key).toBeLessThan(1e-4 + 1e-4 * Math.abs(want));
  }

  // The exported script, run as downloaded, from the run folder.
  await nav(page, "export");
  const [download] = await Promise.all([page.waitForEvent("download"), page.locator("#ex-script").click()]);
  const script = fs.readFileSync(await download.path(), "utf8");
  expect(script).toContain(READ_LINE);
  expect(script).not.toContain(runDir);
  const scriptDir = fs.mkdtempSync(path.join(os.tmpdir(), "opnca-export-"));
  fs.writeFileSync(path.join(scriptDir, "analysis.R"), script);
  const exported = spawnSync(rscript, ["--vanilla", path.join(scriptDir, "analysis.R")], { cwd: runDir, encoding: "utf8", timeout: 120000 });
  expect(exported.status, exported.stderr).toBe(0);
  expect(fs.existsSync(path.join(runDir, "opnca-parameters.csv"))).toBe(true);
});

test("a changed input file makes the replay stop", async ({ page }) => {
  const file = path.join(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-guard-")), "guard.R");
  const copy = fs.mkdtempSync(path.join(os.tmpdir(), "opnca-run-copy-"));
  fs.mkdirSync(path.join(copy, "input"));
  fs.writeFileSync(path.join(copy, "input", "analysis.csv"), fs.readFileSync(path.join(runDir, "input", "analysis.csv"), "utf8") + "\n");
  await page.goto(server.url);
  await expect(page.locator("#codegen-output")).toContainText(READ_LINE);
  const code = await page.locator("#codegen-output").textContent();
  fs.writeFileSync(file, "library(opnca)\n" + code + "\n");
  const ran = spawnSync(rscript, ["--vanilla", file], { cwd: copy, encoding: "utf8", timeout: 120000 });
  expect(ran.status).not.toBe(0);
  expect(ran.stderr).toMatch(/md5sum/);
});
