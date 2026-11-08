// Help drawer: a short, view-specific explanation plus the things that are easy
// to miss. Opens from the topbar button or with "?" (when not typing).
(function () {
  "use strict";

  var HELP = {
    data: {
      title: "Loading data",
      steps: [
        "Pick a demo or drop a CSV (up to 5 MB). It is read by this R session and never leaves your machine.",
        "Check that the subject, time, concentration and route columns were guessed correctly; change them if not. The route is required: iv-bolus, iv-infusion or extravascular (aliases such as iv, infusion, po and oral work).",
        "Fix anything under Data checks before analysing. Errors block the analysis, notes do not."
      ],
      tips: ["The dataset chip at the top shows what is loaded.", "Loading new data clears results that no longer describe it."]
    },
    profiles: {
      title: "Looking at profiles",
      steps: [
        "Choose a subject to see its concentration-time curve and the points behind it.",
        "Click a point (or use the Points table) to exclude it by hand. Click the cross to restore it.",
        "Excluded points are drawn as grey crosses and are not joined by the line or used in any fit."
      ],
      tips: ["Exclusions made here carry through to Results, Morphometry, FIM and Export."]
    },
    codegen: {
      title: "Choosing an analysis",
      steps: [
        "Start from a preset, then adjust the BLQ policy and the terminal-phase rules. The route column is required (see the Data view).",
        "Terminal-phase options appear only when you ask for half-life-dependent parameters.",
        "Run it, and copy the equivalent R code to repeat the analysis in a script."
      ],
      tips: ["Excluded points are bridged over like missing values unless you choose a no-bridge policy."]
    },
    results: {
      title: "Reading results",
      steps: [
        "Every parameter for every profile is in the table; dashes explain themselves (for example no terminal phase).",
        "Pick a grouping view in Group by (None, Dose, Route, or the columns and combinations you set up on the Data view) to split the table, the summary statistics, the plots and the exports; switching views does not recalculate anything.",
        "Plots show the profiles and the distribution of any parameter you pick."
      ],
      tips: ["Change the rules and re-run if a terminal fit looks wrong; you cannot pick terminal points by hand."]
    },
    export: {
      title: "Exporting",
      steps: [
        "Download parameters (wide or long), summary statistics, and figures at publication size.",
        "The analysis record lists the settings, rules, exclusions and a fingerprint of the data, with an R script that repeats the run.",
        "Morphometry and FIM tables appear under Advanced analyses once you have run those tools."
      ],
      tips: ["A banner warns when the data or exclusions changed after the analysis ran."]
    },
    morphometry: {
      title: "Morphometry",
      steps: [
        "Reconstructs each subject's curve with an uncertainty band and compares what the cohort shares.",
        "Choose a subject to see its reconstruction and its own tables.",
        "Excluded observations are left out of the reconstruction and drawn as crosses."
      ],
      tips: ["Change exclusions afterwards and the run is marked out of date instead of silently replaced."]
    },
    fim: {
      title: "FIM model comparison",
      steps: [
        "Cohort mode ranks structures across all subjects. Profile mode compares them for one subject. Initial estimates turns NCA results into starting values.",
        "In Compare models the lowest AIC is not automatically the best model: check that it is well identified.",
        "Tick up to four models to overlay their fitted curves on the plot."
      ],
      tips: ["Excluded observations are dropped before fitting and shown as crosses.", "Models outside the best ten are fitted when you first tick them."]
    },
    "dose-proportionality": {
      title: "Dose proportionality",
      steps: [
        "Load a table with one row per subject and dose and an exposure value (the demo dose_proportionality_sample.csv is one), choose the three columns, and assess.",
        "The strict and liberal decisions answer different questions and are both shown, each with its criterion and limits: read the one you need, and do not take one for the other.",
        "A good log-log fit and dose proportionality are separate: the model adequacy card says whether a straight line describes the data, the decision cards whether the slope is close enough to 1."
      ],
      tips: ["The model needs positive doses and exposures.", "Several observations from one subject are not independent; the SE method on the power model card says how that was handled."]
    },
    bioequivalence: {
      title: "Bioequivalence",
      steps: [
        "Load a crossover or parallel-group table (the demo be_2x2_sample.csv is one), check the period and treatment columns, and read the study design the data show.",
        "Choose the design. A built-in design compares treatment T with R; a custom design lists the treatments and the sequence each subject followed, and is drafted from the orders found in the data.",
        "Assess. Each metric shows the ratio, its interval against the limits and the decision the function returned; a value the core does not compute is marked not available, with the reason."
      ],
      tips: ["The BLQ rules and unit labels come from the Analyze view, so the exposure matches the NCA results.", "The bootstrap and the sensitivity analysis are for the 2x2 design; the joint test is not available for a custom design."]
    },
    outliers: {
      title: "Outliers",
      steps: [
        "Pick the rule tiers to screen with, then run the screen.",
        "Review by profile: flagged points are proposed, tick or untick them (or click them on the chart).",
        "Apply commits only the difference between what you have ticked and what is already excluded."
      ],
      tips: ["Every exclusion is labelled with its source, a rule or manual.", "Restore all exclusions starts over."]
    }
  };

  var SHORTCUTS = [["?", "Open or close this help"], ["Esc", "Close dialogs"]];

  var dialog = document.getElementById("help-dialog");
  var button = document.getElementById("help-button");
  if (!dialog || !button || typeof dialog.showModal !== "function") {
    if (button) { button.hidden = true; }
    return;
  }
  var body = document.getElementById("help-body");
  var current = "data";

  function list(items, ordered) {
    var el = document.createElement(ordered ? "ol" : "ul");
    items.forEach(function (t) {
      var li = document.createElement("li");
      li.textContent = t;
      el.appendChild(li);
    });
    return el;
  }

  function render() {
    var page = HELP[current] || HELP.data;
    body.innerHTML = "";
    var h = document.createElement("h3");
    h.textContent = page.title;
    body.appendChild(h);
    body.appendChild(list(page.steps, true));
    var h2 = document.createElement("h4");
    h2.textContent = "Good to know";
    body.appendChild(h2);
    body.appendChild(list(page.tips, false));
    var h3 = document.createElement("h4");
    h3.textContent = "Keyboard";
    body.appendChild(h3);
    var dl = document.createElement("dl");
    dl.className = "help-keys";
    SHORTCUTS.forEach(function (s) {
      var dt = document.createElement("dt");
      var kbd = document.createElement("kbd");
      kbd.textContent = s[0];
      dt.appendChild(kbd);
      var dd = document.createElement("dd");
      dd.textContent = s[1];
      dl.appendChild(dt);
      dl.appendChild(dd);
    });
    body.appendChild(dl);
    var foot = document.createElement("p");
    foot.className = "muted small";
    foot.textContent = "Every analysis step shows the equivalent R code, so anything you do here can be repeated in a script.";
    body.appendChild(foot);
  }

  function open() { render(); if (!dialog.open) { dialog.showModal(); } }
  function close() { if (dialog.open) { dialog.close(); } }

  button.addEventListener("click", function () { if (dialog.open) { close(); } else { open(); } });
  document.getElementById("help-close").addEventListener("click", close);
  dialog.addEventListener("click", function (event) { if (event.target === dialog) { close(); } });
  document.addEventListener("opnca:view", function (event) { current = event.detail.view; if (dialog.open) { render(); } });
  document.addEventListener("keydown", function (event) {
    if (event.key !== "?" || event.ctrlKey || event.metaKey || event.altKey) { return; }
    var t = event.target;
    if (t && (/^(input|textarea|select)$/i.test(t.tagName) || t.isContentEditable)) { return; }
    event.preventDefault();
    if (dialog.open) { close(); } else { open(); }
  });
})();
