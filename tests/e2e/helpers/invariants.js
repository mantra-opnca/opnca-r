// Properties that must hold after *any* sequence of user actions. Used by the
// workflow specs (after every step of a journey) and the pseudo-random spec
// (after every random action). Each returns a list of human-readable
// problems; an empty list means healthy.
const VIEWS = ["data", "profiles", "codegen", "results", "export", "morphometry", "fim", "outliers", "dose-proportionality", "bioequivalence"];

// Wait for in-flight work to finish: no busy buttons, no loading overlay.
// The profile viewer debounces rule edits by 350 ms, so give that a moment
// to start before looking for the busy state.
async function settle(page, opts) {
  const timeout = (opts && opts.timeout) || 30000;
  await page.waitForTimeout(450);
  await page.waitForFunction(
    () => !document.querySelector("button.busy") && !document.querySelector(".pv-loading"),
    null,
    { timeout }
  );
  await page.waitForTimeout(120);
}

async function pageState(page) {
  return page.evaluate((views) => {
    const visible = (el) => !!(el.offsetWidth || el.offsetHeight || el.getClientRects().length);
    const panels = Array.from(document.querySelectorAll(".tab-panel")).filter((p) => !p.hidden && visible(p));
    const selected = Array.from(document.querySelectorAll(".tab-button")).filter((b) => b.getAttribute("aria-selected") === "true");
    const hashView = (location.hash || "").replace(/^#\/?/, "");

    // Text a user would read, minus areas that legitimately echo raw data.
    const skip = ["#data-preview", "#pv-points", "#pv-candidates", "pre", "script", "style", ".js-plotly-plot", "#codegen-form option", "select"];
    const clone = document.querySelector("main.views").cloneNode(true);
    skip.forEach((sel) => clone.querySelectorAll(sel).forEach((n) => n.remove()));
    clone.querySelectorAll("[hidden]").forEach((n) => n.remove());
    const text = clone.textContent || "";

    const unnamed = [];
    document.querySelectorAll("button, select, input:not([type=hidden]), textarea").forEach((el) => {
      if (!visible(el) && el.type !== "file") { return; }
      const name = (el.getAttribute("aria-label") || el.getAttribute("title") || "").trim() ||
        (el.labels && el.labels.length ? Array.from(el.labels).map((l) => l.textContent).join("").trim() : "") ||
        (el.tagName === "BUTTON" ? el.textContent.trim() : "");
      if (!name) {
        unnamed.push(el.tagName.toLowerCase() + (el.id ? "#" + el.id : "") + (el.name ? "[name=" + el.name + "]" : "") +
          (el.className ? "." + String(el.className).split(" ").join(".") : "") + " in " + ((el.closest("[id]") || {}).id || "?"));
      }
    });

    const plots = Array.from(document.querySelectorAll(".js-plotly-plot")).filter(visible).map((p) => {
      const svg = p.querySelector(".main-svg");
      const box = svg ? svg.getBoundingClientRect() : null;
      return { id: p.id, ok: !!box && box.width > 40 && box.height > 40 };
    });

    return {
      hashView, validViews: views,
      visiblePanels: panels.map((p) => p.id.replace("panel-", "")),
      selectedNav: selected.map((b) => b.getAttribute("data-tab")),
      title: (document.getElementById("view-title") || {}).textContent,
      navTitleFor: selected.length ? selected[0].textContent.replace(/^\s*[\d·]\s*/, "").trim() : null,
      text,
      overflow: document.documentElement.scrollWidth - window.innerWidth,
      unnamed, plots,
      errorSurface: {
        status: !!document.querySelector("#status.status-error") && (document.getElementById("status").textContent || "").trim().length > 0,
        toast: !!document.querySelector(".toast-error"),
        banner: Array.from(document.querySelectorAll(".banner-error")).some((b) => !b.hidden && visible(b)),
        qcError: !!document.querySelector("#qc-card.qc-error")
      },
      busy: document.querySelectorAll("button.busy").length,
      terminal: {
        mode: window.opncaIntent ? window.opncaIntent.terminalMode() : null,
        debug: JSON.stringify({ hash: location.hash, capable: window.opncaQc && window.opncaQc.summary && window.opncaQc.summary.n_terminal_capable, busy: document.querySelectorAll(".busy").length, qcBlocking: window.opncaQc && window.opncaQc.blocking }),
        rulesVisible: !!document.getElementById("pv-rules-card") && visible(document.getElementById("pv-rules-card")),
        lineToggleVisible: visible(document.getElementById("pv-line")),
        profilesVisible: !document.getElementById("panel-profiles").hidden && !document.getElementById("pv-body").hidden,
        regressionDrawn: /Terminal regression/.test((document.getElementById("pv-chart") || {}).textContent || ""),
        halfLifeBadges: document.querySelectorAll(".pv-thumb-badge .badge-ok").length,
        anTerminalOpen: document.getElementById("an-terminal").open
      }
    };
  }, VIEWS);
}

const BAD_TEXT = /\b(undefined|NaN|Infinity|\[object Object\]|null)\b/;

async function checkInvariants(page, monitor, opts) {
  const o = opts || {};
  const problems = [];
  const seen = monitor.flush();
  seen.pageErrors.forEach((e) => problems.push("uncaught exception: " + e));
  seen.consoleErrors.forEach((e) => problems.push("console error: " + e));
  seen.serverErrors.forEach((e) => problems.push("server error: " + e));
  seen.requestFailures.forEach((e) => problems.push("request failed: " + e));

  const st = await pageState(page);

  // A rejected request is fine - but the user has to be told.
  if (seen.clientErrors.length > 0 && !(st.errorSurface.status || st.errorSurface.toast || st.errorSurface.banner || st.errorSurface.qcError)) {
    problems.push("request(s) rejected but nothing visible told the user: " + seen.clientErrors.join(" | "));
  }
  if (st.visiblePanels.length !== 1) {
    problems.push("expected exactly one visible view, found: " + JSON.stringify(st.visiblePanels));
  } else {
    if (st.selectedNav.length !== 1 || st.selectedNav[0] !== st.visiblePanels[0]) {
      problems.push("nav selection " + JSON.stringify(st.selectedNav) + " does not match visible view " + st.visiblePanels[0]);
    }
    if (st.navTitleFor && st.title && st.title.trim() !== st.navTitleFor) {
      problems.push("top-bar title '" + st.title.trim() + "' does not match nav item '" + st.navTitleFor + "'");
    }
  }
  const bad = BAD_TEXT.exec(st.text);
  if (bad) {
    const at = st.text.indexOf(bad[0]);
    problems.push("visible text contains '" + bad[0] + "': ..." + st.text.slice(Math.max(0, at - 40), at + 40).replace(/\s+/g, " ") + "...");
  }
  if (st.overflow > 2 && !o.allowOverflow) {
    problems.push("page scrolls horizontally by " + st.overflow + "px");
  }
  if (st.unnamed.length) {
    problems.push("controls without an accessible name: " + st.unnamed.slice(0, 5).join(", "));
  }
  st.plots.filter((p) => !p.ok).forEach((p) => problems.push("chart #" + p.id + " is visible but did not render"));
  // Terminal-phase machinery is shown if and only if it is an estimand.
  const tp = st.terminal;
  if (tp.profilesVisible && tp.mode && tp.mode !== "on") {
    if (tp.rulesVisible) { problems.push("terminal rules are shown although the terminal phase is '" + tp.mode + "' " + tp.debug); }
    if (tp.lineToggleVisible) { problems.push("terminal line toggle is shown although the terminal phase is '" + tp.mode + "'"); }
    if (tp.regressionDrawn) { problems.push("a terminal regression is drawn although the terminal phase is '" + tp.mode + "'"); }
    if (tp.halfLifeBadges) { problems.push("half-life badges are shown although the terminal phase is '" + tp.mode + "'"); }
  }
  if (tp.mode && tp.mode !== "on" && tp.anTerminalOpen) {
    problems.push("the Analyze terminal-rules section is open although the terminal phase is '" + tp.mode + "'");
  }
  if (st.busy) {
    problems.push(st.busy + " button(s) still busy after the action settled");
  }
  return { problems, state: st, seen };
}

module.exports = { settle, checkInvariants, pageState, VIEWS };
