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
      xaxis: merge({ title: { text: "Time", standoff: 8 } }, axis),
      yaxis: merge({ title: { text: "Concentration", standoff: 8 } }, axis),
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
  function draw(el, traces, layoutObject) {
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
    if (el.data) {
      Plotly.purge(el);
    }
    el.classList.remove("js-plotly-plot");
    el.innerHTML = "";
  }

  return { colors: colors, layout: layout, config: config, palette: PALETTE, draw: draw, clear: clear };
})();
