// Spawns a real `opnca_app()` R process for Playwright specs to drive.
// Deliberately does not use Playwright's `webServer` option: opnca_app()
// binds a fresh ephemeral port each launch and prints that exact URL,
// which webServer's fixed-URL-polling model doesn't fit - each spec file
// starts and stops its own process directly instead.
//
// stopApp() writes a line to the child's stdin rather than killing the
// process from Node. opnca_app() itself spawns the real server as a
// *grandchild* OS process (via processx); Node's child.kill() only signals
// its immediate child (this "holder" script), which would silently orphan
// that grandchild. Asking the holder to call session$stop() itself instead
// exercises the real cleanup path (processx's kill_tree()) and is also a
// more faithful test of the actual public API.
const { spawn } = require("child_process");

function rscriptCommand() {
  return process.env.RSCRIPT_PATH || "Rscript";
}

// `options.args` is extra R source appended to the opnca_app() call, e.g.
// 'allowed_hosts = "proxy.example"'. Specs that pass it always spawn their
// own app, ignoring OPNCA_APP_URL.
function startApp(options) {
  options = options || {};
  // Point the specs at an already-running app (e.g. `opnca_app()` in an R
  // session, or a dev server) instead of spawning one.
  if (process.env.OPNCA_APP_URL && !options.args) {
    return Promise.resolve({ url: process.env.OPNCA_APP_URL, process: null });
  }
  return new Promise((resolve, reject) => {
    const script = [
      "library(opnca)",
      "session <- opnca_app(browse = FALSE" + (options.args ? ", " + options.args : "") + ")",
      'cat("OPNCA_APP_URL:", session$url(), "\\n")',
      "con <- file('stdin', 'r')",
      "while (TRUE) {",
      "  line <- readLines(con, n = 1)",
      "  if (length(line) == 0 || identical(line, 'STOP')) break",
      "}",
      "session$stop()"
    ].join("\n");

    const child = spawn(rscriptCommand(), ["--vanilla", "-e", script], {
      stdio: ["pipe", "pipe", "pipe"]
    });

    let buffer = "";
    let settled = false;

    const timeout = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill();
        reject(new Error("Timed out waiting for opnca_app() to report its URL:\n" + buffer));
      }
    }, 30000);

    const onData = (chunk) => {
      buffer += chunk.toString();
      const match = /OPNCA_APP_URL:\s*(\S+)/.exec(buffer);
      if (match && !settled) {
        settled = true;
        clearTimeout(timeout);
        resolve({ url: match[1], process: child });
      }
    };

    child.stdout.on("data", onData);
    child.stderr.on("data", onData);

    child.on("exit", (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(new Error("opnca_app() process exited early (code " + code + "):\n" + buffer));
      }
    });
  });
}

function stopApp(child) {
  if (!child || child.killed) {
    return;
  }
  child.stdin.write("STOP\n");
  child.stdin.end();
  // Safety net: if the holder doesn't exit promptly (e.g. session$stop()
  // itself hung), fall back to a hard kill rather than leaking the test run.
  const forceKillTimer = setTimeout(() => {
    if (!child.killed) {
      child.kill();
    }
  }, 5000);
  child.once("exit", () => clearTimeout(forceKillTimer));
}

module.exports = { startApp, stopApp };
