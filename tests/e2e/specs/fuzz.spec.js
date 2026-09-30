// Pseudo-random but plausible user sessions (see helpers/fuzz.js). After every
// action the shared invariants must hold. A failure prints the seed, the step
// and the full action trace, and writes the trace to test-results/, so it can
// be replayed exactly:
//
//   FUZZ_SEED=1234 FUZZ_STEPS=40 npx playwright test specs/fuzz.spec.js
//
// Knobs:
//   FUZZ_SEEDS   comma-separated seeds for the default run (default "11,22,33")
//   FUZZ_SEED    a single seed (overrides FUZZ_SEEDS)
//   FUZZ_STEPS   actions per session (default 30)
//   FUZZ_RANDOM  set to N to also run N sessions with fresh time-based seeds
//                (the seeds are printed, so a red run can be reproduced)
const fs = require("fs");
const path = require("path");
const { test, expect } = require("@playwright/test");
const { startApp, stopApp } = require("../helpers/opnca-app");
const { attachMonitor } = require("../helpers/monitor");
const { settle, checkInvariants } = require("../helpers/invariants");
const { makeRng, chooseAction } = require("../helpers/fuzz");

// Sessions are independent: one failing seed must not hide the others.

const STEPS = Number(process.env.FUZZ_STEPS || 30);
let seeds = (process.env.FUZZ_SEEDS || "11,22,33").split(",").map((s) => Number(s.trim())).filter(Number.isFinite);
if (process.env.FUZZ_SEED) {
  seeds = [Number(process.env.FUZZ_SEED)];
}
for (let i = 0; i < Number(process.env.FUZZ_RANDOM || 0); i++) {
  seeds.push((Date.now() + i * 7919) % 1000000007);
}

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

for (const seed of seeds) {
  test("random session, seed " + seed, async ({ page }, testInfo) => {
    test.setTimeout(STEPS * 20000 + 60000);
    const rng = makeRng(seed);
    const trace = [];
    const monitor = attachMonitor(page);

    await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/cohort_sample.csv", { data: {} });
    await page.goto(baseUrl);
    await expect(page.locator("#preview-card")).toBeVisible();

    const fail = async (step, description, problems) => {
      const file = path.join(testInfo.outputDir, "fuzz-trace-seed-" + seed + ".json");
      fs.mkdirSync(testInfo.outputDir, { recursive: true });
      fs.writeFileSync(file, JSON.stringify({ seed, steps: STEPS, failedAt: step, trace, problems }, null, 2));
      await page.screenshot({ path: path.join(testInfo.outputDir, "fuzz-fail-seed-" + seed + ".png"), fullPage: true }).catch(() => {});
      throw new Error(
        "Invariant broken at step " + step + " (" + description + ") with seed " + seed + ":\n  - " +
        problems.join("\n  - ") + "\n\nReplay: FUZZ_SEED=" + seed + " FUZZ_STEPS=" + (step + 1) +
        " npx playwright test specs/fuzz.spec.js\n\nActions so far:\n" +
        trace.map((t, i) => "  " + i + ". " + t).join("\n")
      );
    };

    for (let step = 0; step < STEPS; step++) {
      const action = chooseAction(rng);
      let description;
      try {
        description = (await action.run({ page, rng, baseUrl })) || null;
      } catch (err) {
        trace.push(action.name + " (threw)");
        await fail(step, action.name, ["action could not be performed by a user: " + String(err.message).split("\n")[0]]);
      }
      trace.push(description === null ? "(skipped) " + action.name : description);
      try {
        await settle(page);
      } catch (err) {
        await fail(step, description || action.name, ["the app never became idle: " + String(err.message).split("\n")[0]]);
      }
      const { problems } = await checkInvariants(page, monitor);
      if (problems.length) {
        await fail(step, description || action.name, problems);
      }
    }

    // Recovery: whatever happened, a clean dataset must still analyse.
    await page.request.post(baseUrl.replace(/\/$/, "") + "/api/v1/datasets/demo/cohort_sample.csv", { data: {} });
    await page.goto(baseUrl);
    await page.evaluate(() => { try { localStorage.clear(); } catch (e) { /* ignore */ } });
    await page.reload();
    await expect(page.locator("#preview-card")).toBeVisible();
    await page.locator('.tab-button[data-tab="codegen"]').click();
    await expect(page.locator("#codegen-preview")).toBeEnabled();
    await page.locator("#codegen-preview").click();
    await expect(page.locator("#rs-params tbody tr").first()).toBeVisible({ timeout: 30000 });
    await settle(page);
    const { problems } = await checkInvariants(page, monitor);
    expect(problems, "recovery run after seed " + seed).toEqual([]);
    testInfo.annotations.push({ type: "actions", description: trace.join(" | ") });
  });
}
