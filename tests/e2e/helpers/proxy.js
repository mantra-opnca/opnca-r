// A minimal reverse proxy for specs (opnca-r#24): serves an upstream opnca
// app under a path prefix on its own loopback port, strips the prefix before
// forwarding (as Posit Workbench and code-server do) and sends its own Host
// header, so the app sees a non-loopback authority. A request for the prefix
// without its trailing slash is forwarded as "/", like those platforms do.
const http = require("http");

// `routes` maps several prefixes to their own upstreams on one origin (as a
// launcher serving many sessions does); otherwise `upstream` and `prefix`.
// `extraHeaders` are added to every forwarded request, as a launcher injects
// its API token (opnca-r#40).
function startProxy({ upstream, prefix = "/some/prefix/", host = "proxy.example", routes, extraHeaders = {} }) {
  const table = Object.entries(routes || { [prefix]: upstream }).map(([p, u]) => ({ prefix: p, bare: p.replace(/\/$/, ""), target: new URL(u) }));
  const server = http.createServer((req, res) => {
    const incoming = new URL(req.url, "http://placeholder");
    const route = table.find((r) => incoming.pathname === r.bare || incoming.pathname.startsWith(r.prefix));
    if (!route) {
      res.writeHead(404, { "Content-Type": "text/plain" });
      res.end("not under a prefix");
      return;
    }
    const rest = incoming.pathname === route.bare ? "/" : incoming.pathname.slice(route.prefix.length - 1);
    const headers = Object.assign({}, req.headers, { host: host }, extraHeaders);
    const upstreamReq = http.request(
      { hostname: route.target.hostname, port: route.target.port, method: req.method, path: rest + incoming.search, headers: headers },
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
      const origin = "http://127.0.0.1:" + server.address().port;
      resolve({
        origin: origin,
        url: origin + table[0].prefix,
        close: () => new Promise((done) => server.close(done))
      });
    });
  });
}

module.exports = { startProxy };
