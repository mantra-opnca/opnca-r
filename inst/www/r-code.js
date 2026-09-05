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

  return { render: render, quote: quote, rVector: rVector, valuesEqual: valuesEqual };
})();
