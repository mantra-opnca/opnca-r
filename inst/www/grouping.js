// Grouping views (opnca-r#37): pure helpers shared by the Data, Analyze, Results and
// Export views. A *view* is one way to display results by profile metadata: None,
// Dose, Route, one additional column, or an explicit combination of two or more
// columns. The Data view declares the available columns and combinations; a run calls
// opnca() once with every column the usable views need, and each view's summary is the
// package's summary(fit, by = <columns>). Nothing here computes a statistic.
(function () {
  var MISSING = "(missing)";
  var SEP = " × ";
  var BUILTIN_LABELS = { none: "None", dose: "Dose", route: "Route" };

  function asArray(x) {
    return x === null || x === undefined ? [] : [].concat(x);
  }

  // Same encoding as R's URLencode(reserved = TRUE), so an id made here equals one made
  // by the R preset reader.
  function enc(text) {
    return encodeURIComponent(text).replace(/[!'()*]/g, function (c) {
      return "%" + c.charCodeAt(0).toString(16).toUpperCase();
    });
  }

  function viewId(kind, columns) {
    columns = asArray(columns);
    if (kind === "none" || kind === "dose" || kind === "route") {
      return kind;
    }
    if (kind === "column") {
      return "col:" + enc(columns[0]);
    }
    return "combo:" + columns.map(enc).join("+");
  }

  function defaultLabel(columns) {
    return asArray(columns).join(SEP);
  }

  // Filename-safe text for a set of views, derived from the columns (not the label), so
  // renaming a combination never renames its file. The server recomputes it.
  function slugs(views) {
    var seen = {};
    return views.map(function (v) {
      var base = v.kind === "none" ? "all-profiles" :
        asArray(v.columns).join("-by-").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || "view";
      var slug = base;
      var k = 2;
      while (seen[slug]) {
        slug = base + "-" + k;
        k += 1;
      }
      seen[slug] = true;
      return slug;
    });
  }

  // The views a declaration offers, in a fixed order: None, Dose, Route, each additional
  // column, then the combinations. `eligible` maps a column to a reason string when that
  // column cannot group the data (it varies within a profile); a view that uses such a
  // column is `disabled` with the reason. A combination is never implied.
  function buildViews(grouping, roles, eligible) {
    eligible = eligible || {};
    grouping = grouping || {};
    var dose = roles && roles.dose;
    var route = roles && roles.route;
    var views = [{ id: "none", label: BUILTIN_LABELS.none, kind: "none", columns: [] }];
    if (dose) {
      views.push({ id: "dose", label: BUILTIN_LABELS.dose, kind: "dose", columns: [dose] });
    }
    if (route) {
      views.push({ id: "route", label: BUILTIN_LABELS.route, kind: "route", columns: [route] });
    }
    asArray(grouping.columns).forEach(function (col) {
      views.push({ id: viewId("column", col), label: col, kind: "column", columns: [col] });
    });
    asArray(grouping.combinations).forEach(function (cmb) {
      var cols = asArray(cmb.columns);
      views.push({
        id: viewId("combination", cols), label: cmb.label || defaultLabel(cols),
        kind: "combination", columns: cols
      });
    });
    var slugList = slugs(views);
    views.forEach(function (v, i) {
      v.slug = slugList[i];
      var bad = v.columns.filter(function (c) { return eligible[c]; });
      v.status = bad.length ? "disabled" : "ok";
      if (bad.length) {
        v.reason = eligible[bad[0]] + "; this view is unavailable.";
      }
    });
    return views;
  }

  // The columns opnca() must group by: those of the usable views, in first-appearance
  // order across the views. The server applies the identical rule.
  function unionColumns(views) {
    var out = [];
    views.forEach(function (v) {
      if (v.status !== "ok") {
        return;
      }
      v.columns.forEach(function (c) {
        if (out.indexOf(c) === -1) {
          out.push(c);
        }
      });
    });
    return out;
  }

  // The label a group shows everywhere: a missing or blank value is its own group.
  function groupLabel(value) {
    if (value === null || value === undefined) {
      return MISSING;
    }
    var text = String(value);
    return text.trim() === "" ? MISSING : text;
  }

  function previewLine(views, defaultId) {
    var names = views.filter(function (v) { return v.status === "ok" && v.kind !== "none"; })
      .map(function (v) { return v.label; });
    var chosen = views.filter(function (v) { return v.id === defaultId; })[0];
    return "Available: " + (names.length ? names.join(", ") : "no grouping beyond None") +
      "; default: " + (chosen ? chosen.label : "None") + ".";
  }

  // A saved or preset `group_by` (one full tuple) becomes additional columns plus, for two
  // or more columns, ONE explicit combination of the whole tuple, which is the default
  // view, so the user sees what they had. Role columns (Dose, Route, ...) are not
  // additional columns; they stay usable inside the combination. Returns null for nothing.
  function migrateLegacy(groupBy, roles, columns) {
    var legacy = asArray(groupBy).filter(function (c) { return columns.indexOf(c) !== -1; });
    if (!legacy.length) {
      return null;
    }
    var roleColumns = Object.keys(roles || {}).map(function (r) { return roles[r]; })
      .filter(function (c) { return typeof c === "string" && c; });
    var extras = legacy.filter(function (c) { return roleColumns.indexOf(c) === -1; });
    var out = { v: 1, columns: extras, combinations: [], default_view: null };
    if (legacy.length >= 2) {
      out.combinations.push({ label: defaultLabel(legacy), columns: legacy });
      out.default_view = viewId("combination", legacy);
    } else if (legacy[0] === roles.dose) {
      out.default_view = "dose";
    } else if (legacy[0] === roles.route) {
      out.default_view = "route";
    } else if (extras.length === 1) {
      out.default_view = viewId("column", extras[0]);
    }
    return out;
  }

  window.opncaGroupingLib = {
    MISSING: MISSING,
    SEP: SEP,
    asArray: asArray,
    viewId: viewId,
    defaultLabel: defaultLabel,
    slugs: slugs,
    buildViews: buildViews,
    unionColumns: unionColumns,
    groupLabel: groupLabel,
    previewLine: previewLine,
    migrateLegacy: migrateLegacy
  };
})();
