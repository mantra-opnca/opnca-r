// Shared Plotly styling: reads the app's CSS variables at draw time so every
// chart follows the light/dark theme, and gives all views one palette and one
// modebar configuration.
window.opncaPlotTheme = (function () {
  function css(name) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  }

  function colors() {
    return {
      fg: css("--fg"),
      muted: css("--muted"),
      border: css("--border"),
      accent: css("--accent"),
      surface: css("--surface"),
      ok: css("--ok"),
      warn: css("--warn"),
      danger: css("--danger")
    };
  }

  // Categorical palette for per-subject lines; hue-separated and legible on
  // both the light and dark surface.
  var PALETTE = ["#3b82f6", "#e07a1f", "#16a34a", "#c026d3", "#0891b2", "#dc2626", "#7c3aed", "#65a30d"];

  function merge(target, extra) {
    Object.keys(extra || {}).forEach(function (key) {
      var value = extra[key];
      if (value && typeof value === "object" && !Array.isArray(value) && target[key] && typeof target[key] === "object") {
        merge(target[key], value);
      } else {
        target[key] = value;
      }
    });
    return target;
  }

  // An axis title with the declared unit label (opnca-r#32): "Time (day)" once the labels
  // were changed on the Data view, plain "Time" at the defaults, as it always read.
  function axisTitle(text, role, units) {
    return text + (window.opncaUnitSuffix && role ? window.opncaUnitSuffix(role, units) : "");
  }

  function layout(extra) {
    var c = colors();
    var axis = {
      gridcolor: c.border,
      zerolinecolor: c.border,
      linecolor: c.border,
      tickcolor: c.border,
      automargin: true
    };
    var base = {
      paper_bgcolor: "rgba(0,0,0,0)",
      plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: css("--font") || "system-ui, sans-serif", color: c.fg, size: 13 },
      margin: { t: 24, r: 16, b: 48, l: 64 },
      xaxis: merge({ title: { text: axisTitle("Time", "time"), standoff: 8 } }, axis),
      yaxis: merge({ title: { text: axisTitle("Concentration", "concentration"), standoff: 8 } }, axis),
      legend: { orientation: "h", y: -0.22, font: { color: c.fg } },
      hoverlabel: { bgcolor: c.surface, bordercolor: c.border, font: { color: c.fg } }
    };
    return merge(base, extra || {});
  }

  var config = {
    responsive: true,
    displaylogo: false,
    modeBarButtonsToRemove: ["lasso2d", "select2d", "autoScale2d"],
    toImageButtonOptions: { format: "png", scale: 2 }
  };

  // Plotly.react() keeps the size a chart was last drawn at, so a chart
  // drawn while its panel was hidden (or before the window was resized) would
  // stay too wide or too narrow. Re-measure the container after every draw.
  // `opts.figure` (an id from opncaFigures) makes the chart an exportable figure: its
  // traces and layout are cached for the Export view and it gets an "Export figure" control.
  function draw(el, traces, layoutObject, opts) {
    if (opts && opts.figure && window.opncaFigures) {
      window.opncaFigures.observe(el, traces, layoutObject, opts.figure);
    }
    return Plotly.react(el, traces, layoutObject, config).then(function () {
      if (el.offsetWidth > 0) {
        Plotly.Plots.resize(el);
      }
    });
  }

  // Every view that draws with Plotly (including the older Morphometry / FIM /
  // Outliers views) gets the same re-measure after each draw.
  ["newPlot", "react"].forEach(function (name) {
    var original = Plotly[name];
    Plotly[name] = function (target) {
      var promise = original.apply(Plotly, arguments);
      var el = typeof target === "string" ? document.getElementById(target) : target;
      if (promise && promise.then) {
        return promise.then(function (gd) {
          if (el && el.offsetWidth > 0) {
            Plotly.Plots.resize(el);
          }
          return gd;
        });
      }
      return promise;
    };
  });

  // Empty a chart container completely (Plotly.purge alone leaves the
  // "js-plotly-plot" marker class behind, which makes an empty container look
  // like a chart that failed to render).
  function clear(el) {
    if (window.opncaFigures) {
      window.opncaFigures.cleared(el);
    }
    if (el.data) {
      Plotly.purge(el);
    }
    el.classList.remove("js-plotly-plot");
    el.innerHTML = "";
  }

  // A "Log scale" button for a concentration-time chart, placed just above it.
  // `redraw` is called after each toggle; the view passes `axis()` into its
  // yaxis so the chart follows the button. Zero and negative concentrations
  // cannot be drawn on a log axis (Plotly leaves them out), which the
  // button's tooltip says.
  function logToggle(chartEl, redraw) {
    var on = false;
    var bar = document.createElement("div");
    bar.className = "rs-toolbar log-toggle-bar";
    var button = document.createElement("button");
    button.type = "button";
    button.className = "ghost";
    button.textContent = "Log scale";
    button.setAttribute("aria-pressed", "false");
    button.title = "Plot concentration on a log axis (zero and negative values are not shown)";
    button.addEventListener("click", function () {
      on = !on;
      button.setAttribute("aria-pressed", String(on));
      redraw();
    });
    bar.appendChild(button);
    chartEl.parentNode.insertBefore(bar, chartEl);
    return {
      isLog: function () { return on; },
      axis: function (extra) {
        var a = { title: { text: axisTitle("Concentration", "concentration"), standoff: 8 }, type: on ? "log" : "linear" };
        Object.keys(extra || {}).forEach(function (k) { a[k] = extra[k]; });
        return a;
      }
    };
  }

  return { colors: colors, layout: layout, axisTitle: axisTitle, config: config, palette: PALETTE, draw: draw, clear: clear, logToggle: logToggle };
})();
