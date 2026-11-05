// A minimal reverse proxy for specs (opnca-r#24): serves an upstream opnca
// app under a path prefix on its own loopback port, strips the prefix before
// forwarding (as Posit Workbench and code-server do) and sends its own Host
// header, so the app sees a non-loopback authority. A request for the prefix
// without its trailing slash is forwarded as "/", like those platforms do.
const http = require("http");

function startProxy({ upstream, prefix = "/some/prefix/", host = "proxy.example" }) {
  const target = new URL(upstream);
  const bare = prefix.replace(/\/$/, "");
  const server = http.createServer((req, res) => {
    const incoming = new URL(req.url, "http://placeholder");
    let rest;
    if (incoming.pathname === bare) {
      rest = "/";
    } else if (incoming.pathname.startsWith(prefix)) {
      rest = incoming.pathname.slice(prefix.length - 1);
    } else {
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end("not under the prefix");
      return;
    }
    const headers = Object.assign({}, req.headers, { host: host });
    const upstreamReq = http.request(
      { hostname: target.hostname, port: target.port, method: req.method, path: rest + incoming.search, headers: headers },
      (upstreamRes) => {
        res.writeHead(upstreamRes.statusCode, upstreamRes.headers);
        upstreamRes.pipe(res);
      }
    );
    upstreamReq.on("error", (err) => {
      res.writeHead(502, { "Content-Type": "text/plain" });
      res.end(String(err));
    });
    req.pipe(upstreamReq);
  });
  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const port = server.address().port;
      resolve({
        url: "http://127.0.0.1:" + port + prefix,
        close: () => new Promise((done) => server.close(done))
      });
    });
  });
}

module.exports = { startProxy };
