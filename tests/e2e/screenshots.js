// Regenerates the screenshots used by the pkgdown "app tour" article
// (vignettes/articles/img/). Run against a real app so the figures show real
// results, not fixtures:
//
//   cd tests/e2e && npm ci && node screenshots.js
//
// or point it at an already-running app with OPNCA_APP_URL=http://127.0.0.1:PORT
// (e.g. `opnca_app()` from an R session). Output is deterministic apart from
// the package version shown in the rail.
const path = require("path");
const fs = require("fs");
const { startApp, stopApp } = require("./helpers/opnca-app");

function loadChromium() {
  try {
    return require("@playwright/test").chromium;
  } catch (e) {
    return require("playwright-core").chromium;
  }
}

const OUT = path.join(__dirname, "..", "..", "vignettes", "articles", "img");

// One entry per figure: a name, the colour scheme / viewport, and an async
// `prepare(page)` that drives the app into the state to capture.
const SHOTS = [
  { name: "data-view-light", scheme: "light", width: 1280, height: 900, prepare: prepareData },
  { name: "data-view-dark", scheme: "dark", width: 1280, height: 900, prepare: prepareData },
  { name: "data-view-phone", scheme: "light", width: 390, height: 800, prepare: prepareData },
  { name: "profile-viewer", scheme: "light", width: 1280, height: 900, prepare: prepareViewer },
  { name: "profile-viewer-log", scheme: "light", width: 1280, height: 900, prepare: prepareViewerLog },
  { name: "profile-viewer-rules", scheme: "light", width: 1280, height: 900, prepare: prepareViewerRules },
  { name: "profile-viewer-dark", scheme: "dark", width: 1280, height: 900, prepare: prepareViewer }
];

async function prepareData(page) {
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await page.waitForFunction(() =>
    document.getElementById("dataset-label").textContent.includes("cohort_sample.csv"));
  // Subject count arrives from a follow-up request.
  await page.waitForFunction(() =>
    /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
}

// The viewer opens on the first profile; wait until the engine's answer and
// the plot have both landed before capturing.
async function openViewer(page) {
  await prepareData(page);
  await page.locator('.tab-button[data-tab="profiles"]').click();
  await page.waitForSelector("#pv-summary .stat");
  await page.waitForSelector("#pv-chart .main-svg");
  await page.waitForTimeout(500);
}

async function prepareViewer(page) {
  await openViewer(page);
}

async function prepareViewerLog(page) {
  await openViewer(page);
  await page.locator("#pv-log").click();
  await page.waitForTimeout(300);
}

// Tighten "minimum points" and let the view re-run: the selected window,
// half-life and the per-profile badges all change.
async function prepareViewerRules(page) {
  await openViewer(page);
  await page.locator("#pv-log").click();
  await page.locator('#pv-rules [data-rule="min_points"]').fill("6");
  await page.waitForFunction(() => /Points\s*6/.test(document.getElementById("pv-summary").textContent));
  await page.locator('#pv-rules [data-rule="min_points"]').blur();
  await page.waitForTimeout(500);
}

(async () => {
  const chromium = loadChromium();
  let started = null;
  let url = process.env.OPNCA_APP_URL;
  if (!url) {
    started = await startApp();
    url = started.url;
  }
  fs.mkdirSync(OUT, { recursive: true });
  const browser = await chromium.launch(
    process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}
  );
  try {
    for (const shot of SHOTS) {
      const context = await browser.newContext({
        colorScheme: shot.scheme,
        viewport: { width: shot.width, height: shot.height },
        reducedMotion: "reduce"
      });
      const page = await context.newPage();
      await page.goto(url);
      await page.waitForSelector("#preview-card:not([hidden])");
      await shot.prepare(page);
      await page.screenshot({ path: path.join(OUT, shot.name + ".png"), fullPage: true });
      await context.close();
      console.log("wrote", shot.name + ".png");
    }
  } finally {
    await browser.close();
    if (started) {
      stopApp(started.process);
    }
  }
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
