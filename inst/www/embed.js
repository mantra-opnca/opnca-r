// Guidance hook for an embedding launcher (opnca-r#63; the launcher's
// "embedded guidance v1" contract). A host page on this app's own origin that
// frames it can ask for one of a few controls marked data-target="opnca.*" to
// be outlined, so a tutorial can point at it, and can ask whether the run on
// screen is saved. The app draws the outline itself; the host never reads or
// writes this page.
//
// Request (parent -> app):  {type: "guidance", v: 1, op, id, seq}
//   op "highlight" | "clear" | "condition"; no id for "clear".
// Reply (app -> parent):    {type: "guidance-reply", v: 1, op, id, seq, state}
//   highlight: "shown" | "absent" (not on screen now) | "unknown" (no such id)
//   condition: true | false, or "unknown"; "clear" gets no reply.
//
// Only a message from window.parent on this page's own origin is read; any
// other sender or shape is ignored without a reply, and replies go to the
// sender on this origin only. A highlight never moves focus, changes view,
// clicks or changes state. Asking again for the element already outlined does
// nothing, so a host may poll; the page scrolls only when the outline moves.
// The ids must match .opnca_app_guidance in R/app-server.R (listed on health).
(function () {
  if (window.parent === window) {
    return; // not framed: nothing to answer
  }
  var VERSION = 1;
  var TARGETS = ["opnca.nav.export", "opnca.export.save"];
  var CONDITIONS = {
    "opnca.run.saved": function () {
      return typeof window.opncaRunSaved === "function" && window.opncaRunSaved() === true;
    }
  };
  var RING = "opnca-guidance-target";
  var ID_RE = /^[a-z][a-z0-9-]*(\.[a-z0-9-]+)+$/;
  var OPS = { highlight: true, clear: true, condition: true };
  var ringed = null;

  function parse(d) {
    if (!d || typeof d !== "object" || Array.isArray(d)) return null;
    if (d.type !== "guidance" || d.v !== VERSION) return null;
    if (typeof d.op !== "string" || !OPS.hasOwnProperty(d.op)) return null;
    if (typeof d.seq !== "number" || Math.floor(d.seq) !== d.seq) return null;
    if (d.op === "clear") return { op: "clear", seq: d.seq };
    if (typeof d.id !== "string" || !ID_RE.test(d.id)) return null;
    return { op: d.op, id: d.id, seq: d.seq };
  }

  function isShown(el) {
    return el.isConnected && !el.closest("[hidden]") && el.getClientRects().length > 0;
  }

  function findShown(id) {
    // Compare attributes rather than building a selector from the id.
    var all = document.querySelectorAll("[data-target]");
    for (var i = 0; i < all.length; i++) {
      if (all[i].getAttribute("data-target") === id && isShown(all[i])) return all[i];
    }
    return null;
  }

  function clearRing() {
    if (ringed) ringed.classList.remove(RING);
    ringed = null;
  }

  function highlight(id) {
    if (TARGETS.indexOf(id) < 0) {
      clearRing();
      return "unknown";
    }
    var el = findShown(id);
    if (!el) {
      clearRing();
      return "absent";
    }
    if (el === ringed && el.classList.contains(RING)) return "shown";
    clearRing();
    el.classList.add(RING);
    ringed = el;
    el.scrollIntoView({ block: "nearest", inline: "nearest" });
    return "shown";
  }

  function condition(id) {
    return CONDITIONS.hasOwnProperty(id) ? CONDITIONS[id]() : "unknown";
  }

  window.addEventListener("message", function (event) {
    if (event.origin !== window.location.origin || event.source !== window.parent) return;
    var req = parse(event.data);
    if (!req) return;
    if (req.op === "clear") {
      clearRing();
      return;
    }
    var state = req.op === "highlight" ? highlight(req.id) : condition(req.id);
    event.source.postMessage(
      { type: "guidance-reply", v: VERSION, op: req.op, id: req.id, seq: req.seq, state: state },
      window.location.origin
    );
  });
})();
