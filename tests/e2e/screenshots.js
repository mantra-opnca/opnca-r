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
  { name: "data-view-phone", scheme: "light", width: 390, height: 800, prepare: prepareData }
];

async function prepareData(page) {
  await page.locator('[data-demo="cohort_sample.csv"]').click();
  await page.waitForFunction(() =>
    document.getElementById("dataset-label").textContent.includes("cohort_sample.csv"));
  // Subject count arrives from a follow-up request.
  await page.waitForFunction(() =>
    /Subjects\s*\d+/.test(document.getElementById("data-stats").textContent));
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
