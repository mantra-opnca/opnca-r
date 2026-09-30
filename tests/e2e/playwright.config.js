// @ts-check
const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: "./specs",
  timeout: 60_000,
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: "list",
  use: {
    trace: "retain-on-failure",
    // Fail fast with a clear message rather than waiting out the whole test
    // timeout on an element that never becomes clickable.
    actionTimeout: 10_000,
    navigationTimeout: 20_000,
    // Use a system Chromium (e.g. CHROMIUM_PATH=/opt/pw-browsers/chromium-*/chrome-linux/chrome)
    // when the bundled browser build is not installed.
    launchOptions: process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}
  }
});
