// Starts a real foreground opnca_serve() (opnca-r#25) and waits for its
// OPNCA_READY line. `prelude` is R code run first (to write a fixture, say);
// `args` is the R source of the opnca_serve() arguments. stopServe() sends
// SIGINT, the orderly stop, and resolves with the exit code.
const { spawn } = require("child_process");

function startServe({ prelude = "", args }) {
  const script = (prelude ? prelude + "\n" : "") + "opnca::opnca_serve(" + args + ")";
  return new Promise((resolve, reject) => {
    const child = spawn(process.env.RSCRIPT_PATH || "Rscript", ["--vanilla", "-e", script], {
      stdio: ["ignore", "pipe", "pipe"]
    });
    let out = "";
    let settled = false;
    const timeout = setTimeout(() => {
      if (!settled) {
        settled = true;
        child.kill("SIGKILL");
        reject(new Error("opnca_serve() did not report ready:\n" + out));
      }
    }, 30000);
    const onData = (chunk) => {
      out += chunk.toString();
      const match = /OPNCA_READY (\{[^\n]*\})/.exec(out);
      if (match && !settled) {
        settled = true;
        clearTimeout(timeout);
        resolve(Object.assign(JSON.parse(match[1]), { process: child }));
      }
    };
    child.stdout.on("data", onData);
    child.stderr.on("data", onData);
    child.on("exit", (code) => {
      if (!settled) {
        settled = true;
        clearTimeout(timeout);
        reject(new Error("opnca_serve() exited early (code " + code + "):\n" + out));
      }
    });
  });
}

function stopServe(server) {
  if (!server || !server.process || server.process.exitCode !== null) {
    return Promise.resolve(server && server.process ? server.process.exitCode : null);
  }
  return new Promise((resolve) => {
    const timer = setTimeout(() => server.process.kill("SIGKILL"), 10000);
    server.process.once("exit", (code) => {
      clearTimeout(timer);
      resolve(code);
    });
    server.process.kill("SIGINT");
  });
}

module.exports = { startServe, stopServe };
