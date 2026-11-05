// The app behind a prefix-stripping reverse proxy that forwards its own Host
// header, as Posit Workbench and code-server do (opnca-r#24).
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { startProxy } = require("../helpers/proxy");
const { attachMonitor } = require("../helpers/monitor");

test.describe.configure({ mode: "serial" });

const PREFIX = "/some/prefix/";

test.describe("plain session with an allowed proxy host", () => {
  let app;
  let proxy;
  test.beforeAll(async () => {
    app = await startApp({ args: 'allowed_hosts = "proxy.example"' });
    proxy = await startProxy({ upstream: app.url, prefix: PREFIX });
  });
  test.afterAll(async () => {
    await proxy.close();
    stopApp(app.process);
  });

  test("loads data, runs an analysis and a background job through the proxy", async ({ page }) => {
    const monitor = attachMonitor(page);
    await page.goto(proxy.url);
    await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample\.csv/);
    await expect(page.locator("#app-version")).not.toBeEmpty();

    await page.locator('[data-demo="cohort_sample.csv"]').click();
    await expect(page.locator("#dataset-label")).toHaveText(/cohort_sample\.csv/);

    await page.locator('.tab-button[data-tab="codegen"]').click();
    await expect(page.locator("#codegen-preview")).toBeEnabled();
    await page.locator("#codegen-preview").click();
    await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });

    await page.locator('.tab-button[data-tab="outliers"]').click();
    await page.locator("#outliers-run").click();
    await expect(page.locator("#outliers-result")).toBeVisible({ timeout: 60000 });

    const seen = monitor.flush();
    expect(seen.serverErrors).toEqual([]);
    expect(seen.clientErrors).toEqual([]);
    expect(seen.requestFailures).toEqual([]);
    expect(seen.pageErrors).toEqual([]);
  });
});

test.describe("base-path session opened without its trailing slash", () => {
  let app;
  let proxy;
  test.beforeAll(async () => {
    app = await startApp({ args: 'base_path = "' + PREFIX + '", allowed_hosts = "proxy.example"' });
    // The session URL already ends in the base path; proxy the server root.
    proxy = await startProxy({ upstream: app.url.replace(PREFIX, "/"), prefix: PREFIX });
  });
  test.afterAll(async () => {
    await proxy.close();
    stopApp(app.process);
  });

  test("assets and API calls resolve under the prefix", async ({ page }) => {
    const requests = [];
    page.on("request", (r) => requests.push(new URL(r.url()).pathname));
    await page.goto(proxy.url.replace(/\/$/, ""));
    await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample\.csv/);
    expect(requests.filter((p) => !p.startsWith(PREFIX) && p !== PREFIX.replace(/\/$/, ""))).toEqual([]);
  });

  test("the session URL itself works without a proxy", async ({ page }) => {
    await page.goto(app.url);
    await expect(page.locator("#dataset-label")).toHaveText(/theoph_sample\.csv/);
  });
});
