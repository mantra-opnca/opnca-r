// A launcher token and cross-site rejection (opnca-r#40).
const http = require("http");
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");
const { startProxy } = require("../helpers/proxy");

test.describe.configure({ mode: "serial" });

const TOKEN = "e2e-api-token-0123456789";
const PRELUDE = [
  'path <- file.path(tempdir(), "analysis.csv")',
  'file.copy(system.file("extdata", "cohort_sample.csv", package = "opnca"), path)'
].join("\n");

let tokened;
let open;
let proxy;
let evil;

test.beforeAll(async () => {
  tokened = await startServe({
    prelude: PRELUDE,
    args: `data_path = path, label = "Token run", allowed_hosts = "proxy.example", api_token = "${TOKEN}"`
  });
  open = await startServe({ prelude: PRELUDE, args: 'data_path = path, label = "Open run"' });
  proxy = await startProxy({
    upstream: tokened.url,
    prefix: "/apps/opnca/",
    extraHeaders: { "X-Opnca-Api-Token": TOKEN }
  });
  // Another site: a page on `localhost` that posts a form to the app on 127.0.0.1.
  evil = await new Promise((resolve) => {
    const server = http.createServer((req, res) => {
      const target = new URL(req.url, "http://placeholder").searchParams.get("target");
      res.writeHead(200, { "Content-Type": "text/html" });
      res.end(
        `<form id="f" method="post" action="${target}api/v1/dataset/exclude" enctype="application/x-www-form-urlencoded">` +
          '<input name="id" value="USUBJID"><input name="time" value="ACTUAL_TIME">' +
          '<input name="profiles" value="cohort-01"><input name="source" value="attacker"></form>' +
          '<script>document.getElementById("f").submit()</script>'
      );
    });
    server.listen(0, "127.0.0.1", () => resolve({ server, port: server.address().port }));
  });
});

test.afterAll(async () => {
  await proxy.close();
  evil.server.close();
  await stopServe(tokened);
  await stopServe(open);
});

const exclusions = (request, base, headers = {}) =>
  request
    .get(base + "api/v1/dataset/exclusions?id=USUBJID&time=ACTUAL_TIME&concentration=CONC", { headers })
    .then((r) => r.json());

test("the app works through a proxy that injects the token", async ({ page }) => {
  const failures = [];
  page.on("response", (r) => {
    if (r.url().includes("/api/v1/") && r.status() >= 400) failures.push(r.status() + " " + r.url());
  });
  await page.goto(proxy.url);
  await expect(page.locator("body")).toContainText("Token run");
  await page.waitForLoadState("networkidle");
  expect(failures).toEqual([]);
});

test("the same session refuses a direct request without the token", async ({ request }) => {
  const meta = await request.get(tokened.url + "api/v1/meta", { headers: { Host: "proxy.example" } });
  expect(meta.status()).toBe(403);
  expect((await meta.json()).error.code).toBe("FORBIDDEN");
  const health = await request.get(tokened.url + "api/v1/health", { headers: { Host: "proxy.example" } });
  expect(health.status()).toBe(200);
  const page = await request.get(tokened.url, { headers: { Host: "proxy.example" } });
  expect(page.status()).toBe(200);
});

test("a form posted from another site changes nothing, with or without a token", async ({ page, request }) => {
  const submit = async (target) => {
    const answered = page.waitForResponse((r) => r.url().includes("/api/v1/dataset/exclude"));
    await page.goto(`http://localhost:${evil.port}/?target=${encodeURIComponent(target)}`);
    return (await answered).status();
  };
  // Without a token: the browser sends Sec-Fetch-Site: cross-site.
  expect(await submit(open.url)).toBe(403);
  expect((await exclusions(request, open.url)).data.excluded_count).toBe(0);

  // With a token the form cannot add the header, so the token route also refuses it;
  // the proxy-injected token must still not let a cross-site form through.
  expect(await submit(proxy.url)).toBe(403);
  expect((await exclusions(request, proxy.url)).data.excluded_count).toBe(0);
});

test("the app's own page can still exclude on a server with no token", async ({ page, request }) => {
  await page.goto(open.url);
  const result = await page.evaluate(async () => {
    const r = await fetch("api/v1/dataset/exclude", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: "USUBJID", time: "ACTUAL_TIME", profiles: ["cohort-01"], source: "manual" })
    });
    return r.status;
  });
  expect(result).toBe(200);
  expect((await exclusions(request, open.url)).data.excluded_count).toBeGreaterThan(0);
});
