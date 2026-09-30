// Shared R code display: a small dependency-free syntax highlighter and a
// copy button. Highlighting only wraps tokens in <span>s, so an element's
// textContent is always exactly the code - existing copy handlers, tests and
// screen readers see plain text.
window.opncaCode = (function () {
  var KEYWORDS = /^(TRUE|FALSE|NULL|NA|NA_real_|NA_integer_|NA_character_|Inf|NaN|function|if|else|for|while|in|return|repeat|next|break)$/;

  function esc(text) {
    return text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function span(kind, text) {
    return '<span class="tok-' + kind + '">' + esc(text) + "</span>";
  }

  function highlight(text) {
    var out = "";
    var i = 0;
    var n = text.length;
    while (i < n) {
      var ch = text.charAt(i);
      var rest;
      var m;
      if (ch === "#") {
        var eol = text.indexOf("\n", i);
        if (eol < 0) { eol = n; }
        out += span("comment", text.slice(i, eol));
        i = eol;
      } else if (ch === '"' || ch === "'") {
        var j = i + 1;
        while (j < n && text.charAt(j) !== ch) {
          if (text.charAt(j) === "\\") { j++; }
          j++;
        }
        j = Math.min(j + 1, n);
        out += span("string", text.slice(i, j));
        i = j;
      } else {
        rest = text.slice(i, i + 64);
        if ((m = /^(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?L?/.exec(rest)) && !/[A-Za-z0-9_.]/.test(text.charAt(i - 1) || " ")) {
          out += span("number", m[0]);
          i += m[0].length;
        } else if ((m = /^[A-Za-z.][A-Za-z0-9._]*/.exec(rest))) {
          var word = m[0];
          var after = text.slice(i + word.length, i + word.length + 40);
          var kind = null;
          if (KEYWORDS.test(word)) { kind = "keyword"; }
          else if (/^\s*\(/.test(after)) { kind = "function"; }
          else if (/^\s*=(?!=)/.test(after)) { kind = "arg"; }
          out += kind ? span(kind, word) : esc(word);
          i += word.length;
        } else if ((m = /^(?:<-|->|\|>|%[^%\s]*%|==|!=|<=|>=|&&|\|\|)/.exec(rest))) {
          out += span("op", m[0]);
          i += m[0].length;
        } else {
          out += esc(ch);
          i += 1;
        }
      }
    }
    return out;
  }

  // Put highlighted code into an existing <pre>.
  function set(pre, text) {
    pre.classList.add("code");
    pre.innerHTML = highlight(text);
  }

  async function copy(text) {
    try {
      await navigator.clipboard.writeText(text);
    } catch (err) {
      // Older browsers / blocked clipboard permission: fall back to a
      // temporary selection.
      var area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      var ok = false;
      try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
      document.body.removeChild(area);
      if (!ok) { throw err; }
    }
  }

  // A self-contained block: language tag, copy button, highlighted code.
  function block(container, options) {
    var opts = options || {};
    container.innerHTML = "";
    var wrap = document.createElement("div");
    wrap.className = "code-block";
    var head = document.createElement("div");
    head.className = "code-head";
    var lang = document.createElement("span");
    lang.className = "code-lang";
    lang.textContent = opts.label || "R";
    var button = document.createElement("button");
    button.type = "button";
    button.className = "ghost small-button code-copy";
    button.textContent = "Copy";
    button.setAttribute("aria-label", "Copy " + (opts.label || "R") + " code to the clipboard");
    var pre = document.createElement("pre");
    pre.className = "code";
    pre.tabIndex = 0;
    head.appendChild(lang);
    head.appendChild(button);
    wrap.appendChild(head);
    wrap.appendChild(pre);
    container.appendChild(wrap);
    button.addEventListener("click", async function () {
      try {
        await copy(pre.textContent);
        button.textContent = "Copied ✓";
        window.opncaSetStatus("Code copied to the clipboard.");
      } catch (err) {
        window.opncaSetStatus("Could not copy: " + err.message + ". Select the code and copy it manually.", true);
      }
      window.setTimeout(function () { button.textContent = "Copy"; }, 1800);
    });
    return {
      set: function (text) { pre.innerHTML = highlight(text); },
      pre: pre
    };
  }

  return { highlight: highlight, set: set, block: block, copy: copy };
})();
