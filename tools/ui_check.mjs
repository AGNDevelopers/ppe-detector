// UI check: drive headless Edge over the DevTools protocol (Node 22+, no packages).
//   node tools/ui_check.mjs [url] [outdir]
// Loads the page, clicks the 4th sample (Buliders: one worker without a hard hat),
// waits for the labelled picture in the viewer, takes desktop and phone screenshots,
// prints the per-type tiles and the newest event.
// Copied from Container-ID-Demo and adapted.
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const url = process.argv[2] || "http://127.0.0.1:8020/";
const out = process.argv[3] || "outputs/ui";
mkdirSync(out, { recursive: true });
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const port = 9333;
const profile = mkdtempSync(join(tmpdir(), "edge-ui-"));
const proc = spawn(edge, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-gpu", "about:blank"], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, id = 0;
const pending = new Map();
const errors = [];
function send(method, params = {}) {
  return new Promise((res, rej) => {
    const i = ++id;
    pending.set(i, { res, rej });
    ws.send(JSON.stringify({ id: i, method, params }));
  });
}
async function evaluate(expr) {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails));
  return r.result.value;
}
async function shot(name, w, h, mobile = false) {
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: h, deviceScaleFactor: 1, mobile });
  await sleep(400);
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true,
    clip: { x: 0, y: 0, width: w, height: await evaluate("document.documentElement.scrollHeight"), scale: 1 } });
  writeFileSync(join(out, name), Buffer.from(r.data, "base64"));
}

try {
  let targets;
  for (let i = 0; i < 50; i++) {
    try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); }
  }
  const page = targets.find((t) => t.type === "page");
  ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  ws.addEventListener("message", (m) => {
    const j = JSON.parse(m.data);
    if (j.id && pending.has(j.id)) { pending.get(j.id).res(j.result || {}); pending.delete(j.id); }
    if (j.method === "Runtime.exceptionThrown") errors.push(j.params.exceptionDetails.exception?.description);
    if (j.method === "Runtime.consoleAPICalled" && j.params.type === "error") errors.push(j.params.args.map((a) => a.value).join(" "));
  });
  await send("Runtime.enable");
  await send("Page.enable");
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  await send("Page.navigate", { url });
  await sleep(2500);
  console.log("status:", await evaluate("document.getElementById('railState').textContent"));
  console.log("samples:", await evaluate("document.querySelectorAll('#samples button').length"));
  console.log("fonts:", await evaluate("document.fonts.ready.then(() => [...document.fonts].filter(f => f.status === 'loaded').map(f => f.family).join(', '))"));
  await evaluate("document.querySelectorAll('#samples button')[3].click()");
  for (let i = 0; i < 60; i++) {
    await sleep(500);
    if (await evaluate("document.getElementById('progress').hidden && !!document.querySelector('#stage img')")) break;
  }
  console.log("viewer:", await evaluate("document.querySelector('#stage img')?.title || '(empty)'"));
  console.log("newest event:", await evaluate("(document.querySelector('#feed .item')?.innerText || '(none)').replace(/\\n/g, ' | ')"));
  console.log("log entries:", await evaluate("document.querySelectorAll('#feed .item').length"));
  console.log("tiles:", await evaluate("[...document.querySelectorAll('#kpis .kpi')].map(k => k.querySelector('span').textContent + ' ' + k.querySelector('b').textContent).join(' / ')"));
  console.log("selected sample:", await evaluate("document.querySelector('.thumb.sel')?.dataset.name || '(none)'"));
  console.log("toasts:", await evaluate("document.getElementById('toasts').innerText || '(none)'"));
  console.log("icons font:", await evaluate("document.fonts.check('16px bootstrap-icons')"));
  await shot("desktop.png", 1366, 900);
  await shot("phone.png", 390, 844, true);
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 900, deviceScaleFactor: 1, mobile: false });
  for (const tab of ["log", "settings", "guide"]) {
    await evaluate(`location.hash = '#${tab}'`);
    await sleep(500);
    console.log(`${tab} tab visible:`, await evaluate(`!document.querySelector('[data-pane=${tab}]').hidden`));
    await shot(`${tab}.png`, 1366, 900);
  }
  await evaluate("location.hash = '#check'");
  console.log("horizontal overflow on phone:", await evaluate("document.documentElement.scrollWidth > window.innerWidth"));
  console.log("page errors:", errors.length ? errors : "(none)");
} finally {
  try { ws?.close(); } catch {}
  proc.kill();
}
