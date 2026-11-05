// Shared R-call code templating (used by the Morphometry/FIM/Outliers tabs'
// generated-code previews; the NCA tab's own codegen.js predates this and
// keeps its bespoke implementation). Given an ordered list of argument specs,
// builds a copy-pasteable `name <- fn(data, arg = value, ...)` call that
// omits any argument still at its default - the same "only show what's
// non-default" convention the NCA tab's generated code already uses, so a
// short call reads as "everything else is the ordinary default."
window.opncaRCode = (function () {
  function quote(value) {
    return '"' + String(value).replace(/\\/g, "\\\\").replace(/"/g, '\\"') + '"';
  }

  function rVector(values, quoted) {
    return "c(" + values.map(function (v) { return quoted ? quote(v) : v; }).join(", ") + ")";
  }

  function valuesEqual(a, b) {
    if (Array.isArray(a) && Array.isArray(b)) {
      return a.length === b.length && a.every(function (v, i) { return v === b[i]; });
    }
    return a === b;
  }

  // args: [{ name, value, default, always, raw }]
  // - value nullish/"" and !always => omitted entirely (a true "not set" optional)
  // - value === default and !always => omitted (already the default)
  // - `raw` is the exact R literal text to emit (caller decides quoting/suffixes)
  function render(assignTo, functionName, dataArgName, args) {
    // Argument text is collected without trailing commas, then joined with
    // ",\n" - R's parser actually accepts a trailing comma before a closing
    // paren (unlike a syntax error in most C-like languages), but parses it
    // as a real extra empty argument rather than simply ignoring it: calling
    // a function with no `...` in its signature (true of every function
    // this app generates code for) then fails at call time with "unused
    // argument (alist())". Verified directly against a real R session
    // before fixing this.
    var argLines = [dataArgName];
    args.forEach(function (arg) {
      if (!arg.always) {
        if (arg.value === null || arg.value === undefined || arg.value === "") {
          return;
        }
        if (arg.default !== undefined && valuesEqual(arg.value, arg.default)) {
          return;
        }
      }
      argLines.push(arg.name + " = " + arg.raw);
    });
    var header = (assignTo ? assignTo + " <- " : "") + functionName + "(";
    return header + "\n" + argLines.map(function (line) { return "  " + line; }).join(",\n") + "\n)";
  }

  // The R variable the generated code uses for the data. A bundled example is
  // the package's own data, so it takes the example's name (theoph_sample);
  // anything else is the user's own data frame, "df" - never "data", which is
  // also the name of a base R function (utils::data).
  function dataName(dataset) {
    var ds = dataset || window.opncaDataset;
    return ds && ds.source && ds.source.kind === "demo" && ds.source.r_name ? ds.source.r_name : "df";
  }

  // The line(s) that put that data in scope: read the example straight from
  // the installed package, read the file a file-backed session (opnca_serve())
  // was started with by its relative path, or note that df is the reader's
  // own data frame.
  function loadLines(dataset) {
    var ds = dataset || window.opncaDataset;
    var source = ds && ds.source;
    if (source && source.kind === "file" && source.relpath) {
      return fileLoadLines(source);
    }
    if (source && source.kind === "demo" && source.file) {
      return [
        "# Example data bundled with the package",
        dataName(ds) + " <- read.csv(system.file(\"extdata\", " + quote(source.file) +
          ", package = " + quote(source.package || "opnca") + "))"
      ];
    }
    return [
      "# df stands for your own data frame, e.g. read from a CSV file (replace the path)",
      "df <- read.csv(\"your_data.csv\")"
    ];
  }

  // A file-backed dataset (opnca-r#27): read with the reader the app used
  // (read.csv(stringsAsFactors = FALSE), or readRDS()), from the path relative
  // to the run folder, and stop if the file is not the one the app analysed.
  function fileLoadLines(source) {
    var path = quote(source.relpath);
    var slash = source.relpath.lastIndexOf("/");
    var where = slash === -1
      ? "the folder that holds " + source.relpath
      : "the folder that holds " + source.relpath.slice(0, source.relpath.indexOf("/")) + "/";
    var read = source.format === "rds"
      ? "df <- readRDS(" + path + ")"
      : "df <- read.csv(" + path + ", stringsAsFactors = FALSE)";
    var lines = ["# Run from " + where + ": this reads the file the app analysed", read];
    if (source.md5) {
      lines.push("# Stop if that file has changed since");
      lines.push("stopifnot(unname(tools::md5sum(" + path + ")) == " + quote(source.md5) + ")");
    }
    return lines;
  }

  // Put generated code in a <pre>, including - when `column` is the app's own
  // OPNCA_EXCLUDED column, which exists only inside the app - the R that
  // recreates that column, so the snippet runs on the reader's own copy of the
  // data. build(exclusionCode) makes the text: exclusionCode is undefined for
  // an ordinary column the data already has, null while there is nothing to
  // exclude (leave the `excluded` argument out), or the setup R to splice in.
  // Returns a promise that settles once the final text is in place.
  function setCode(output, column, build) {
    var internal = column === "OPNCA_EXCLUDED";
    output._codeSeq = (output._codeSeq || 0) + 1;
    var seq = output._codeSeq;
    window.opncaCode.set(output, build(internal ? null : undefined));
    var m = window.opncaMapping ? window.opncaMapping() : {};
    if (!internal || !window.opncaExclusionCode || !m.id || !m.time || !m.concentration) {
      return Promise.resolve();
    }
    var params = new URLSearchParams({ id: m.id, time: m.time, concentration: m.concentration });
    return window.opncaApi.getJson("/api/v1/dataset/exclusions?" + params.toString()).then(function (ex) {
      var rows = [].concat(ex.rows || []);
      if (seq !== output._codeSeq || rows.length === 0) { return; }
      ex.rows = rows;
      window.opncaCode.set(output, build(window.opncaExclusionCode(m, ex)));
    }).catch(function () { /* keep the text without the exclusions */ });
  }

  return { render: render, setCode: setCode, quote: quote, rVector: rVector, valuesEqual: valuesEqual, dataName: dataName, loadLines: loadLines };
})();
