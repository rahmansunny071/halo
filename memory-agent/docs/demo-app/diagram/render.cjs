// Serves this folder, renders scene.js with Excalidraw in headless Chromium, writes ../layout.svg,
// ../layout.excalidraw and a 2x ../layout.png (plus out/layout.png for a visual check).
const { chromium } = require("playwright");
const http = require("http");
const fs = require("fs");
const path = require("path");
const root = __dirname;
const types = { ".js": "text/javascript", ".html": "text/html", ".woff2": "font/woff2", ".json": "application/json", ".svg": "image/svg+xml" };
const server = http.createServer((req, res) => {
  const file = path.join(root, decodeURIComponent(req.url.split("?")[0]));
  if (!file.startsWith(root) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) { res.writeHead(404); return res.end(); }
  res.writeHead(200, { "Content-Type": types[path.extname(file)] || "application/octet-stream" });
  fs.createReadStream(file).pipe(res);
});
server.listen(0, "127.0.0.1", async () => {
  const base = `http://127.0.0.1:${server.address().port}`;
  // CHROMIUM_PATH lets you use an already-installed Chromium when `npx playwright install` cannot download one.
  const browser = await chromium.launch({ executablePath: process.env.CHROMIUM_PATH || undefined });
  const page = await browser.newPage();
  await page.goto(`${base}/index.html`);
  await page.waitForFunction(() => window.ready, null, { timeout: 60000 });
  const r = await page.evaluate(() => window.run());
  const out = path.join(root, "..", "layout");
  fs.writeFileSync(out + ".svg", r.svg);
  fs.writeFileSync(out + ".excalidraw", r.json);
  fs.writeFileSync(path.join(root, "out", "layout.svg"), r.svg);
  const [, width, height] = r.svg.match(/width="([\d.]+)" height="([\d.]+)"/).map(Number);
  const p2 = await browser.newPage({ deviceScaleFactor: 2, viewport: { width: Math.ceil(width), height: Math.ceil(height) } });
  await p2.goto(`${base}/out/layout.svg`);
  await p2.waitForTimeout(800);
  const png = await p2.screenshot();
  fs.writeFileSync(path.join(root, "out", "layout.png"), png);
  fs.writeFileSync(out + ".png", png);
  console.log("wrote", out + ".svg/.excalidraw/.png;", r.svg.length, "bytes of svg");
  await browser.close();
  server.close();
});
