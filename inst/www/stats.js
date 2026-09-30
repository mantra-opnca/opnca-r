// Descriptive statistics used by the Results view. Plain arithmetic on the
// numbers the engine returned - no modelling - matching the conventions PK
// reports use: sample SD (n - 1), CV% = SD / mean, and geometric mean / CV%
// computed on the log scale over strictly positive values only.
window.opncaStats = (function () {
  function finite(values) {
    return values.filter(function (v) { return typeof v === "number" && isFinite(v); });
  }

  function mean(xs) {
    return xs.reduce(function (a, b) { return a + b; }, 0) / xs.length;
  }

  function sd(xs) {
    if (xs.length < 2) {
      return null;
    }
    var m = mean(xs);
    return Math.sqrt(xs.reduce(function (a, b) { return a + (b - m) * (b - m); }, 0) / (xs.length - 1));
  }

  function median(xs) {
    var s = xs.slice().sort(function (a, b) { return a - b; });
    var mid = Math.floor(s.length / 2);
    return s.length % 2 ? s[mid] : (s[mid - 1] + s[mid]) / 2;
  }

  function summarize(values) {
    var xs = finite(values);
    if (xs.length === 0) {
      return { n: 0 };
    }
    var m = mean(xs);
    var s = sd(xs);
    var positive = xs.filter(function (v) { return v > 0; });
    var logs = positive.map(Math.log);
    var logSd = sd(logs);
    return {
      n: xs.length,
      mean: m,
      sd: s,
      cv: s !== null && m !== 0 ? (s / Math.abs(m)) * 100 : null,
      median: median(xs),
      min: Math.min.apply(null, xs),
      max: Math.max.apply(null, xs),
      geoMean: positive.length ? Math.exp(mean(logs)) : null,
      geoCv: logSd !== null ? Math.sqrt(Math.exp(logSd * logSd) - 1) * 100 : null
    };
  }

  return { summarize: summarize, mean: mean, sd: sd, median: median, finite: finite };
})();
