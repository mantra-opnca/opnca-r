// A remembered column mapping is scoped to its dataset, so sessions served
// from one browser origin do not share it (opnca-r#30).
const { test, expect } = require("@playwright/test");
const { startServe, stopServe } = require("../helpers/opnca-serve");
const { startProxy } = require("../helpers/proxy");

test.describe.configure({ mode: "serial" });

// Two datasets with the same columns, as a launcher's analyte runs often have,
// plus a decoy time column a user might pick.
function prelude(name) {
  return [
    'd <- read.csv(system.file("extdata", "cohort_sample.csv", package = "opnca"))',
    "d$ALT_TIME <- d$ACTUAL_TIME * 2",
    "path <- file.path(tempdir(), " + JSON.stringify(name + ".csv") + ")",
    "write.csv(d, path, row.names = FALSE)"
  ].join("\n");
}

const servers = [];
let proxy;

async function serve(name, extra) {
  const s = await startServe({ prelude: prelude(name), args: "data_path = path, label = " + JSON.stringify(name) + ', allowed_hosts = "proxy.example"' + (extra || "") });
  servers.push(s);
  return s;
}

test.beforeAll(async () => {
  const a = await serve("analyte A");
  const b = await serve("analyte B");
  const c = await serve("analyte C", ", persist_mapping = FALSE");
  const d = await serve("analyte D", ', storage_namespace = "run-7"');
  proxy = await startProxy({ routes: { "/apps/a/": a.url, "/apps/b/": b.url, "/apps/c/": c.url, "/apps/d/": d.url } });
});

test.afterAll(async () => {
  await proxy.close();
  for (const s of servers) { await stopServe(s); }
});

const time = (page) => page.locator('[data-mapping-role="time"]');
async function openAt(page, prefix, label) {
  await page.goto(proxy.origin + prefix);
  await expect(page.locator("#dataset-label")).toHaveText(new RegExp(label));
}
const mappingKeys = (page) => page.evaluate(() => Object.keys(window.localStorage).filter((k) => /mapping/.test(k)));

test("a mapping chosen for one dataset is remembered for it and not applied to another", async ({ page }) => {
  await openAt(page, "/apps/a/", "analyte A");
  await page.evaluate(() => window.localStorage.clear());
  await page.reload();
  await expect(time(page)).toHaveValue("ACTUAL_TIME");
  await time(page).selectOption("ALT_TIME");

  await openAt(page, "/apps/b/", "analyte B");
  await expect(time(page)).toHaveValue("ACTUAL_TIME");
  await expect(page.locator(".mapping-from-saved")).toHaveCount(0);

  await openAt(page, "/apps/a/", "analyte A");
  await expect(time(page)).toHaveValue("ALT_TIME");
  await expect(page.locator(".mapping-from-saved")).toContainText("time");

  // Forgetting it goes back to the guesses.
  await page.locator("#mapping-forget").click();
  await expect(time(page)).toHaveValue("ACTUAL_TIME");
  await page.reload();
  await expect(time(page)).toHaveValue("ACTUAL_TIME");
  expect(await mappingKeys(page)).not.toContain("opnca.mapping");
});

test("persist_mapping = FALSE writes nothing and applies nothing remembered", async ({ page }) => {
  await openAt(page, "/apps/c/", "analyte C");
  await page.evaluate(() => window.localStorage.clear());
  await page.reload();
  await time(page).selectOption("ALT_TIME");
  expect(await mappingKeys(page)).toEqual([]);
  await expect(page.locator("#mapping-source-note")).toContainText("not remembered");
  await page.reload();
  await expect(time(page)).toHaveValue("ACTUAL_TIME");
});

test("a storage namespace keeps a session's mapping under its own key", async ({ page }) => {
  await openAt(page, "/apps/d/", "analyte D");
  await time(page).selectOption("ALT_TIME");
  const keys = await mappingKeys(page);
  expect(keys.some((k) => k.startsWith("opnca.run-7.mapping."))).toBe(true);
});
