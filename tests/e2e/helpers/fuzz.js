// Seeded pseudo-random user sessions. The goal is to reach combinations no
// one wrote a test for (upload a strange file *then* step profiles *then*
// tighten a rule *then* resize ...) while staying within what a person could
// actually do: every action is a click, key press, text entry or file chosen
// through the UI - never a call into the page's internals.
//
// Determinism: all choices come from one PRNG (mulberry32) seeded from
// FUZZ_SEED, and every action consumes its random draws whether or not it
// turns out to be applicable, so the same seed replays the same session
// against the same build.
const { EDGE_FILES, good, multiDose } = require("./fixtures");

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function makeRng(seed) {
  const next = mulberry32(seed);
  const rng = {
    float: next,
    int: (n) => Math.floor(next() * n),
    pick: (arr) => arr[Math.floor(next() * arr.length)],
    chance: (p) => next() < p,
    weighted: (entries) => {
      const total = entries.reduce((s, e) => s + e.weight, 0);
      let r = next() * total;
      for (const e of entries) {
        r -= e.weight;
        if (r < 0) { return e; }
      }
      return entries[entries.length - 1];
    }
  };
  return rng;
}

const VIEWS = ["data", "profiles", "codegen", "results", "export", "morphometry", "fim", "outliers", "dose-proportionality", "bioequivalence"];
const VIEWPORTS = [[1280, 900], [1024, 768], [768, 1024], [390, 800]];
const RULE_VALUES = {
  min_points: ["2", "3", "4", "5", "8", "20", "99", ""],
  adjusted_r2_tolerance: ["0.0001", "0.01", "0.5", "0", ""],
  min_adjusted_r2: ["", "0.5", "0.9", "0.99", "1", "1.5"],
  min_half_life_span: ["", "1", "2", "5", "50"],
  max_auc_extrapolated_pct: ["", "5", "20", "100"]
};
const FILTER_TEXT = ["", "S00", "cohort", "(", "[a-z]+", "\\", "%", "éè", "   ", "no match at all"];

// Each action: name, weight, and run(ctx) -> description string, or null if
// it was not applicable in the current state (counted as a no-op).
// ctx = { page, rng, baseUrl }
async function count(loc) { return loc.count(); }
async function enabledVisible(loc) { return (await loc.count()) > 0 && (await loc.first().isVisible()) && (await loc.first().isEnabled()); }

// Navigating to a view can trigger a (re)load of its data; wait for that to
// finish before an action counts or picks among the view's elements, exactly
// as a person would wait for the spinner to stop.
const navTo = async (page, view) => {
  await page.locator('.tab-button[data-tab="' + view + '"]').click();
  // The view's own reload starts a moment after the click; poll for "idle"
  // only once it has had the chance to begin, or a count taken straight away
  // (thumbs, table rows) can describe the previous dataset.
  await page.waitForTimeout(250);
  await page.waitForFunction(
    () => !document.querySelector("button.busy") && !document.querySelector(".pv-loading"),
    null,
    { timeout: 30000 }
  );
};

const ACTIONS = [
  { name: "navigate", weight: 8, run: async ({ page, rng }) => { const v = rng.pick(VIEWS); await navTo(page, v); return "nav -> " + v; } },
  { name: "history", weight: 2, run: async ({ page, rng }) => {
      const how = rng.pick(["back", "forward", "bad-hash", "hash"]);
      const view = rng.pick(VIEWS);
      if (how === "back") { await page.goBack(); }
      else if (how === "forward") { await page.goForward(); }
      else if (how === "bad-hash") { await page.evaluate(() => { location.hash = "#/does-not-exist"; }); }
      else { await page.evaluate((v) => { location.hash = "#/" + v; }, view); }
      return "history " + how + (how === "hash" ? " " + view : "");
  } },
  { name: "load-demo", weight: 3, run: async ({ page, rng }) => {
      const demos = page.locator("[data-demo]");
      const k = rng.int(3);
      await navTo(page, "data");
      if ((await demos.count()) === 0) { return null; }
      await demos.nth(k % (await demos.count())).click();
      return "load demo #" + k;
  } },
  { name: "upload-edge-file", weight: 5, run: async ({ page, rng }) => {
      const file = rng.pick(EDGE_FILES);
      await navTo(page, "data");
      await page.locator("#upload-input").setInputFiles({ name: file.name, mimeType: "text/csv", buffer: Buffer.from(file.csv, "utf8") });
      return "upload " + file.name;
  } },
  { name: "upload-good-file", weight: 1, run: async ({ page, rng }) => {
      const n = 1 + rng.int(8);
      await navTo(page, "data");
      await page.locator("#upload-input").setInputFiles({ name: "good-" + n + ".csv", mimeType: "text/csv", buffer: Buffer.from(good(n), "utf8") });
      return "upload good(" + n + ")";
  } },
  { name: "upload-multidose", weight: 1, run: async ({ page }) => {
      await navTo(page, "data");
      await page.locator("#upload-input").setInputFiles({ name: "multi-dose.csv", mimeType: "text/csv", buffer: Buffer.from(multiDose(), "utf8") });
      return "upload multi-dose file";
  } },
  { name: "remap-column", weight: 5, run: async ({ page, rng }) => {
      const selects = page.locator("#mapping-form select");
      const which = rng.int(6);
      const pickIdx = rng.float();
      await navTo(page, "data");
      const k = await selects.count();
      if (k === 0 || !(await selects.first().isVisible())) { return null; }
      const sel = selects.nth(which % k);
      const opts = await sel.locator("option").count();
      const idx = Math.floor(pickIdx * opts);
      await sel.selectOption({ index: idx });
      return "map select #" + (which % k) + " -> option " + idx;
  } },
  { name: "theme", weight: 1, run: async ({ page }) => { await page.locator("#theme-toggle").click(); return "theme toggle"; } },
  { name: "resize", weight: 1, run: async ({ page, rng }) => {
      const [w, h] = rng.pick(VIEWPORTS);
      await page.setViewportSize({ width: w, height: h });
      return "viewport " + w + "x" + h;
  } },
  { name: "reload", weight: 1, run: async ({ page }) => { await page.reload(); return "reload"; } },

  // Profiles view
  { name: "pv-select", weight: 4, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "profiles");
      const thumbs = page.locator(".pv-thumb:visible");
      const n = await thumbs.count();
      if (n === 0) { return null; }
      const i = Math.floor(r * n);
      await thumbs.nth(i).click();
      return "profile thumb " + i + "/" + n;
  } },
  { name: "pv-keys", weight: 3, run: async ({ page, rng }) => {
      const key = rng.pick(["ArrowLeft", "ArrowRight", "l", "t", "L", "T"]);
      const times = 1 + rng.int(3);
      await navTo(page, "profiles");
      await page.locator("h2:visible").first().focus();
      for (let i = 0; i < times; i++) { await page.keyboard.press(key); }
      return "keys " + key + " x" + times;
  } },
  { name: "pv-rule", weight: 5, run: async ({ page, rng }) => {
      const kind = rng.pick(["min_points", "adjusted_r2_tolerance", "min_adjusted_r2", "min_half_life_span", "max_auc_extrapolated_pct", "exclude_tmax", "require_positive_lambda", "compatibility"]);
      const valueDraw = rng.float();
      await navTo(page, "profiles");
      const input = page.locator('#pv-rules [data-rule="' + kind + '"]');
      if ((await input.count()) === 0 || !(await input.isVisible())) { return null; }
      if (kind === "exclude_tmax" || kind === "require_positive_lambda") {
        await input.setChecked(valueDraw < 0.5);
        return "rule " + kind + " = " + (valueDraw < 0.5);
      }
      if (kind === "compatibility") {
        await input.selectOption(valueDraw < 0.5 ? "pknca" : "sign-first");
        return "rule compatibility";
      }
      const pool = RULE_VALUES[kind];
      const v = pool[Math.floor(valueDraw * pool.length)];
      await input.fill(v);
      return "rule " + kind + " = '" + v + "'";
  } },
  { name: "pv-reset", weight: 1, run: async ({ page }) => {
      await navTo(page, "profiles");
      if (!(await page.locator("#pv-rules-reset").isVisible())) { return null; }
      await page.locator("#pv-rules-reset").click();
      return "rules reset";
  } },
  { name: "pv-toggle-buttons", weight: 2, run: async ({ page, rng }) => {
      const which = rng.pick(["#pv-log", "#pv-line"]);
      await navTo(page, "profiles");
      if (!(await page.locator(which).isVisible())) { return null; }
      await page.locator(which).click();
      return "click " + which;
  } },


  // Exclusions (by hand): the Points table is the accessible route, the plot
  // click the direct one; the ledger restores.
  { name: "pv-exclude-row", weight: 4, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "profiles");
      const thumbs = page.locator(".pv-thumb:visible");
      if ((await thumbs.count()) < 2) { return null; }
      if ((await page.locator("#pv-points tbody tr").count()) === 0) { await thumbs.nth(1).click(); }
      if (!(await page.locator("#pv-points").count())) { return null; }
      await page.locator("#pv-points").evaluate((el) => { el.closest("details").open = true; });
      const rows = page.locator("#pv-points tbody tr");
      const n = await rows.count();
      if (n === 0) { return null; }
      const i = Math.floor(r * n);
      await rows.nth(i).locator("button").click();
      return "toggle exclusion of point row " + i + "/" + n;
  } },
  { name: "pv-exclude-profile", weight: 1, run: async ({ page }) => {
      await navTo(page, "profiles");
      const button = page.locator('#pv-summary [data-action$="-profile"]:visible');
      if ((await button.count()) === 0) { return null; }
      await button.first().click();
      return "toggle exclusion of whole profile";
  } },
  { name: "pv-plot-click", weight: 2, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "profiles");
      const marks = page.locator("#pv-chart .scatterlayer .trace .points path");
      const n = await marks.count();
      if (n === 0 || (await page.locator("#pv-chart").isHidden())) { return null; }
      const box = await marks.nth(Math.floor(r * n)).boundingBox();
      if (!box) { return null; }
      await page.mouse.click(box.x + box.width / 2, box.y + box.height / 2);
      return "click a plotted point";
  } },
  { name: "pv-restore-all", weight: 1, run: async ({ page }) => {
      await navTo(page, "profiles");
      if (!(await page.locator("#pv-exclusions").isVisible())) { return null; }
      await page.locator("#pv-exclusions").evaluate((d) => { d.open = true; });
      const button = page.locator('#pv-exclusions-body [data-action="restore-all"]');
      if ((await button.count()) === 0) { return null; }
      await button.click();
      return "restore all exclusions";
  } },
  { name: "pv-code-copy", weight: 1, run: async ({ page }) => {
      await navTo(page, "profiles");
      if (!(await page.locator("#pv-code-wrap").isVisible())) { return null; }
      await page.locator("#pv-code-wrap").evaluate((d) => { d.open = true; });
      await page.locator("#pv-code .code-copy").click();
      return "copy code from the profiles view";
  } },
  { name: "rs-code-copy", weight: 1, run: async ({ page }) => {
      await navTo(page, "results");
      if (await page.locator("#rs-body").isHidden()) { return null; }
      await page.locator("#rs-code-wrap").evaluate((d) => { d.open = true; });
      await page.locator("#rs-code .code-copy").click();
      return "copy code from the results view";
  } },

  // Export view
  { name: "export-download", weight: 2, run: async ({ page, rng }) => {
      await navTo(page, "export");
      if (await page.locator("#ex-body").isHidden()) { return null; }
      const which = rng.pick(["#ex-wide", "#ex-long", "#ex-summary", "#ex-record", "#ex-script", "#ex-fig-go"]);
      if (which === "#ex-fig-go") {
        await page.locator("#ex-fig").selectOption(rng.pick(["profiles", "box"]));
        await page.locator("#ex-fig-format").selectOption(rng.pick(["png", "svg"]));
      }
      const [file] = await Promise.all([page.waitForEvent("download", { timeout: 15000 }), page.locator(which).click()]);
      await file.path();
      return "export " + which;
  } },
  { name: "ex-code-copy", weight: 1, run: async ({ page }) => {
      await navTo(page, "export");
      if (await page.locator("#ex-body").isHidden()) { return null; }
      await page.locator("#ex-code .code-copy").click();
      return "copy the exported script";
  } },

  // Analyze view
  { name: "an-preset", weight: 3, run: async ({ page, rng }) => {
      const p = rng.pick(["standard", "steady_state", "all", "none"]);
      await navTo(page, "codegen");
      await page.locator('[data-preset="' + p + '"]').click();
      return "preset " + p;
  } },
  { name: "an-metric", weight: 3, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "codegen");
      const boxes = page.locator('#codegen-form input[name^="metric_"]');
      const n = await boxes.count();
      const i = Math.floor(r * n);
      await boxes.nth(i).click({ force: true });
      return "toggle metric #" + i;
  } },
  { name: "an-options", weight: 2, run: async ({ page, rng }) => {
      const engine = rng.pick(["tensor", "reference"]);
      const blq = rng.pick(["conventional", "censored_lognormal"]);
      const which = rng.pick(["engine", "blq"]);
      await navTo(page, "codegen");
      if (which === "engine") { await page.locator('#codegen-form select[name="engine"]').selectOption(engine); }
      else { await page.locator('#codegen-form select[name="blq_method"]').selectOption(blq); }
      return which === "engine" ? "engine " + engine : "blq " + blq;
  } },
  { name: "an-run", weight: 7, run: async ({ page, rng }) => {
      const twice = rng.chance(0.15);
      await navTo(page, "codegen");
      const button = page.locator("#codegen-preview");
      if (!(await button.isEnabled())) {
        await page.locator("#an-blocked").waitFor({ state: "visible", timeout: 2000 });
        return "run blocked (banner shown)";
      }
      await button.click();
      // A second click while the first is in flight must be harmless.
      if (twice) { await button.click({ timeout: 500, force: true }).catch(() => {}); }
      return "run analysis" + (twice ? " (double-click)" : "");
  } },
  { name: "an-copy", weight: 1, run: async ({ page }) => { await navTo(page, "codegen"); await page.locator("#codegen-copy").click(); return "copy code"; } },

  // Results view
  { name: "rs-tab", weight: 4, run: async ({ page, rng }) => {
      const t = rng.pick(["params", "summary", "profiles", "boxplots"]);
      await navTo(page, "results");
      const tab = page.locator("#rs-tab-" + t);
      if (!(await tab.isVisible())) { return null; }
      await tab.click();
      return "results tab " + t;
  } },
  { name: "rs-group", weight: 2, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "results");
      const sel = page.locator("#rs-group");
      if (!(await sel.isVisible())) { return null; }
      const values = await sel.locator("option:not([disabled])").evaluateAll((o) => o.map((x) => x.value));
      if (!values.length) { return null; }
      await sel.selectOption(values[Math.floor(r * values.length)]);
      return "group by option";
  } },
  { name: "rs-filter", weight: 2, run: async ({ page, rng }) => {
      const text = rng.pick(FILTER_TEXT);
      await navTo(page, "results");
      const input = page.locator("#rs-filter");
      if (!(await input.isVisible())) { return null; }
      await input.fill(text);
      return "filter '" + text + "'";
  } },
  { name: "rs-sort", weight: 2, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "results");
      const heads = page.locator("#rs-params th");
      const n = await heads.count();
      if (n === 0 || !(await heads.first().isVisible())) { return null; }
      await heads.nth(Math.floor(r * n)).click();
      return "sort column";
  } },
  { name: "rs-plot", weight: 3, run: async ({ page, rng }) => {
      const p = rng.pick(["overlay", "mean", "grid"]);
      await navTo(page, "results");
      const tab = page.locator("#rs-tab-profiles");
      if (!(await tab.isVisible())) { return null; }
      await tab.click();
      await page.locator('[data-plot="' + p + '"]').click();
      return "profile plot " + p;
  } },
  { name: "rs-log-page", weight: 2, run: async ({ page, rng }) => {
      const which = rng.pick(["log", "next", "prev"]);
      await navTo(page, "results");
      const tab = page.locator("#rs-tab-profiles");
      if (!(await tab.isVisible())) { return null; }
      await tab.click();
      const target = { log: "#rs-log", next: "#rs-grid-next", prev: "#rs-grid-prev" }[which];
      if (!(await enabledVisible(page.locator(target)))) { return "no-op " + which; }
      await page.locator(target).click();
      return "results " + which;
  } },
  { name: "rs-box-chip", weight: 2, run: async ({ page, rng }) => {
      const r = rng.float();
      await navTo(page, "results");
      const tab = page.locator("#rs-tab-boxplots");
      if (!(await tab.isVisible())) { return null; }
      await tab.click();
      const chips = page.locator("#rs-box-picker .chip");
      const n = await chips.count();
      if (n === 0) { return null; }
      await chips.nth(Math.floor(r * n)).click();
      return "box chip";
  } },

  // Advanced views (only the fast one runs by default)
  { name: "outliers-run", weight: 1, run: async ({ page }) => {
      await navTo(page, "outliers");
      await page.locator("#outliers-run").click();
      return "run outlier screen";
  } },
  { name: "outliers-tier", weight: 2, run: async ({ page, rng }) => {
      await navTo(page, "outliers");
      const name = rng.pick(["run_observation", "run_trajectory", "run_metric", "loto_sensitivity", "bias_sensitivity"]);
      await page.locator('#outliers-form input[name="' + name + '"]').evaluate((el) => el.click());
      return "toggle outlier tier " + name;
  } },
  { name: "outliers-apply", weight: 2, run: async ({ page, rng }) => {
      await navTo(page, "outliers");
      if (await page.locator("#outliers-result").isHidden()) { return null; }
      const id = rng.pick(["#outliers-apply-observation", "#outliers-apply-trajectory", "#outliers-apply-metric", "#outliers-clear-exclusions"]);
      if (!(await enabledVisible(page.locator(id)))) { return null; }
      await page.locator(id).click();
      return "outliers: " + id;
  } },
  { name: "outliers-tab", weight: 1, run: async ({ page, rng }) => {
      await navTo(page, "outliers");
      const tabs = page.locator("#outliers-tables [role=tab]:visible");
      const n = await tabs.count();
      if (n === 0) { return null; }
      await tabs.nth(Math.floor(rng.float() * n)).click();
      return "outliers tab";
  } },
  { name: "morphometry-run", weight: 1, run: async ({ page }) => {
      await navTo(page, "morphometry");
      await page.locator("#morphometry-run").click();
      return "run morphometry";
  } },
  { name: "morphometry-subject", weight: 1, run: async ({ page, rng }) => {
      await navTo(page, "morphometry");
      const chips = page.locator("#morphometry-profile-selector .subject-chip:visible");
      const n = await chips.count();
      if (n === 0) { return null; }
      await chips.nth(Math.floor(rng.float() * n)).click();
      return "morphometry subject";
  } },
  { name: "outliers-review", weight: 3, run: async ({ page, rng }) => {
      await navTo(page, "outliers");
      if (await page.locator("#outliers-result").isHidden()) { return null; }
      const chips = page.locator("#outliers-profile-selector .subject-chip:visible");
      const n = await chips.count();
      if (n === 0) { return null; }
      await chips.nth(Math.floor(rng.float() * n)).click();
      const boxes = page.locator("#ol-points tbody input[type=checkbox]:visible");
      const m = await boxes.count();
      const r = rng.float();
      if (m > 0 && r < 0.6) { await boxes.nth(Math.floor(rng.float() * m)).click(); return "review: toggled a point"; }
      const which = rng.pick(["#ol-apply-selection", "#ol-reset-selection"]);
      if (await enabledVisible(page.locator(which))) { await page.locator(which).click(); return "review: " + which; }
      return "review: picked a profile";
  } },
  { name: "fim-mode-run", weight: 1, run: async ({ page, rng }) => {
      await navTo(page, "fim");
      // Starting values are quick; the structure search is left to the workflow spec.
      await page.locator("#fim-mode-select").selectOption("initial_estimates");
      if (rng.float() < 0.7) { await page.locator("#fim-run").click(); return "run FIM (initial estimates)"; }
      return "FIM mode initial_estimates";
  } },
  { name: "fim-profile-run", weight: 1, run: async ({ page, rng }) => {
      await navTo(page, "fim");
      await page.locator("#fim-mode-select").selectOption("profile");
      const chips = page.locator("#fim-profile-selector .subject-chip:visible");
      const n = await chips.count();
      if (n === 0) { return null; }
      await chips.nth(Math.floor(rng.float() * n)).click();
      await page.locator("#fim-run").click();
      return "run FIM in profile mode";
  } },
  { name: "fim-compare", weight: 3, run: async ({ page, rng }) => {
      await navTo(page, "fim");
      if ((await page.locator(".fim-compare").count()) === 0 || !(await page.locator(".fim-compare").first().isVisible())) { return null; }
      const r = rng.float();
      if (r < 0.25) {
        await page.locator(".fim-controls select").selectOption(rng.pick(["aic", "bic", "gic", "deviance"]));
        return "compare: criterion";
      }
      if (r < 0.55) {
        const toggles = page.locator(".fim-controls input[type=checkbox]");
        await toggles.nth(Math.floor(rng.float() * await toggles.count())).click();
        return "compare: filter toggle";
      }
      if (r < 0.85) {
        const boxes = page.locator(".fim-compare-table tbody input[type=checkbox]:visible");
        const m = await boxes.count();
        if (m === 0) { return null; }
        await boxes.nth(Math.floor(rng.float() * m)).click();
        return "compare: tick a model";
      }
      const more = page.getByRole("button", { name: /^Show (all \d+|fewer)$/ });
      if (await enabledVisible(more)) { await more.first().click(); return "compare: show all / fewer"; }
      return null;
  } },
  { name: "fim-tab", weight: 1, run: async ({ page, rng }) => {
      await navTo(page, "fim");
      const tabs = page.locator("#fim-tables > [role=tablist] [role=tab]:visible, #fim-tables > .tab-strip [role=tab]:visible");
      const n = await tabs.count();
      if (n === 0) { return null; }
      await tabs.nth(Math.floor(rng.float() * n)).click();
      return "fim tab";
  } }
];

function chooseAction(rng) {
  return rng.weighted(ACTIONS);
}

module.exports = { makeRng, ACTIONS, chooseAction, VIEWS };
