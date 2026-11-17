// Guidance hook for an embedding launcher (opnca-r#63): a host page on the
// app's own origin frames it, asks for controls to be outlined, and asks
// whether the run on screen is saved. The host page is served by a Playwright
// route on the app's origin, so nothing is added to inst/www.
const fs = require("fs");
const os = require("os");
const path = require("path");
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");

test.describe.configure({ mode: "serial" });

const runDir = fs.realpathSync(fs.mkdtempSync(path.join(os.tmpdir(), "opnca-guidance-")));
let server;

test.beforeAll(async () => {
  server = await startServe({
    prelude: [
      "run <- " + JSON.stringify(runDir),
      'dir.create(file.path(run, "input"))',
      'file.copy(system.file("extdata", "grouped_sample.csv", package = "opnca"), file.path(run, "input", "analysis.csv"))'
    ].join("\n"),
    args: 'data_path = file.path(run, "input", "analysis.csv"), output_dir = run, lock_dataset = TRUE'
  });
});
test.afterAll(async () => { await stopServe(server); });

const HOST = `<!doctype html><html><head><title>host</title></head><body>
<iframe id="app" title="opnca" src="./" style="width:1280px;height:900px"></iframe>
<script>
  window.replies = [];
  window.addEventListener("message", (e) => {
    if (e.source === document.getElementById("app").contentWindow) window.replies.push(e.data);
  });
  window.ask = (m) => document.getElementById("app").contentWindow.postMessage(m, location.origin);
</script></body></html>`;

let seq = 0;
async function ask(page, op, id) {
  const n = ++seq;
  await page.evaluate((m) => window.ask(m), { type: "guidance", v: 1, op, id, seq: n });
  if (op === "clear") return null;
  await expect.poll(() => page.evaluate((s) => window.replies.some((r) => r.seq === s), n)).toBe(true);
  return page.evaluate((s) => window.replies.find((r) => r.seq === s).state, n);
}

async function openHost(page) {
  await page.route(server.url + "__guidance-host.html", (route) =>
    route.fulfill({ status: 200, contentType: "text/html", body: HOST }));
  await page.goto(server.url + "__guidance-host.html");
  const app = page.frameLocator("#app");
  await expect(app.locator("#dataset-label")).toHaveText(/analysis\.csv/);
  return app;
}

test("outlines the Export rail button and the save button, and reports a finished save", async ({ page }) => {
  const app = await openHost(page);

  expect(await ask(page, "highlight", "opnca.nav.export")).toBe("shown");
  await expect(app.locator('[data-target="opnca.nav.export"]')).toHaveClass(/opnca-guidance-target/);
  // Not on screen: the Export view is not open and nothing has run.
  expect(await ask(page, "highlight", "opnca.export.save")).toBe("absent");
  await expect(app.locator(".opnca-guidance-target")).toHaveCount(0);
  expect(await ask(page, "highlight", "opnca.nope.here")).toBe("unknown");
  expect(await ask(page, "condition", "opnca.run.saved")).toBe(false);
  expect(await ask(page, "condition", "opnca.run.other")).toBe("unknown");

  // The user runs the analysis and opens Export; the hook did none of this.
  await app.locator('.tab-button[data-tab="codegen"]').click();
  await app.locator('[data-preset="standard"]').click();
  await app.locator("#codegen-preview").click();
  await expect(app.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
  await app.locator('.tab-button[data-tab="export"]').click();
  await expect(app.locator("#ex-save-box")).toBeVisible();

  expect(await ask(page, "highlight", "opnca.export.save")).toBe("shown");
  await expect(app.locator("#ex-save")).toHaveClass(/opnca-guidance-target/);
  await expect(app.locator(".opnca-guidance-target")).toHaveCount(1);
  expect(await ask(page, "condition", "opnca.run.saved")).toBe(false);

  await app.locator("#ex-save-mean").uncheck();
  await app.locator("#ex-save").click();
  await expect(app.locator("#ex-save-status")).toContainText("Saved", { timeout: 60000 });
  expect(await ask(page, "condition", "opnca.run.saved")).toBe(true);

  await ask(page, "clear");
  await expect(app.locator(".opnca-guidance-target")).toHaveCount(0);

  // An analysis with other settings is not saved yet.
  const frame = page.mainFrame().childFrames()[0];
  const savedId = await frame.evaluate(() => window.opncaResults.configId);
  await app.locator('.tab-button[data-tab="codegen"]').click();
  await app.locator('[data-preset="all"]').click();
  await app.locator("#codegen-preview").click();
  await expect.poll(() => frame.evaluate(() => window.opncaResults && window.opncaResults.configId),
    { timeout: 30000 }).not.toBe(savedId);
  expect(await ask(page, "condition", "opnca.run.saved")).toBe(false);
});

test("a highlight changes no view and moves no focus", async ({ page }) => {
  const app = await openHost(page);
  const frame = page.mainFrame().childFrames()[0];
  const before = await frame.evaluate(() => [location.hash, document.activeElement && document.activeElement.tagName]);
  expect(await ask(page, "highlight", "opnca.nav.export")).toBe("shown");
  const after = await frame.evaluate(() => [location.hash, document.activeElement && document.activeElement.tagName]);
  expect(after).toEqual(before);
  await expect(app.locator("#panel-export")).toBeHidden();
});

test("ignores a message that is not from its parent or not the fixed shape", async ({ page }) => {
  const app = await openHost(page);
  const frame = page.mainFrame().childFrames()[0];
  // From the app's own window: right origin, wrong source.
  await frame.evaluate(() => window.postMessage(
    { type: "guidance", v: 1, op: "highlight", id: "opnca.nav.export", seq: 900 }, location.origin));
  // From the parent, but not the contract's shape.
  for (const m of [
    "highlight opnca.nav.export",
    { type: "guidance", v: 2, op: "highlight", id: "opnca.nav.export", seq: 901 },
    { type: "guidance", v: 1, op: "click", id: "opnca.nav.export", seq: 902 },
    { type: "guidance", v: 1, op: "highlight", id: ".tab-button", seq: 903 }
  ]) {
    await page.evaluate((x) => window.ask(x), m);
  }
  await page.waitForTimeout(300);
  await expect(app.locator(".opnca-guidance-target")).toHaveCount(0);
  expect(await page.evaluate(() => window.replies.length)).toBe(0);
});
