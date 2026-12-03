// Live sources check: drive headless Edge over CDP (Node 22+, no packages) through the Checker's
// three live paths and print what the page shows.
//   node tools/live_check.mjs <app url> <video file> <rtsp url> [outdir]
// 1. Video & webcam -> open a video file (file picker set over CDP), let it play, read the result.
// 2. Webcam: headless Edge never grants a real camera, so getUserMedia is stubbed with a canvas
//    showing a sample photo (canvas.captureStream), the same trick as in LPR-Demo.
// 3. Network camera: connect to the RTSP url and follow the signal state for ~50 s (use
//    LPR-Demo's tools/rtsp_loop.py --drop-every 25 --drop-for 8 to see a drop and reconnect).
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";

const [url = "http://127.0.0.1:8020/", videoFile, rtsp, out = "outputs/ui-live"] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const port = 9334;
const profile = mkdtempSync(join(tmpdir(), "edge-live-"));
const proc = spawn(edge, ["--headless=new", `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  "--no-first-run", "--disable-gpu", "--autoplay-policy=no-user-gesture-required", "about:blank"], { stdio: "ignore" });

const RATE_PROBE = `window.__rate = { t0: 0, checks: 0, paints: 0 };
  const f0 = window.fetch; window.fetch = (u, o) => { if (String(u).startsWith("/api/frame")) { if (!__rate.t0) __rate.t0 = performance.now(); __rate.checks++; } return f0(u, o); };
  const d0 = CanvasRenderingContext2D.prototype.drawImage;
  CanvasRenderingContext2D.prototype.drawImage = function (...a) { if (this.canvas.id === "videoOut") __rate.paints++; return d0.apply(this, a); };`;
const RATES = `(() => { const s = (performance.now() - __rate.t0) / 1000; const r = __rate;
  const out = \`\${(r.checks / s).toFixed(1)} checks/s, \${(r.paints / s).toFixed(1)} pictures/s over \${s.toFixed(0)} s\`;
  window.__rate = { t0: 0, checks: 0, paints: 0 }; return out; })()`;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ws, id = 0;
const pending = new Map();
const errors = [];
function send(method, params = {}) {
  return new Promise((res) => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
}
async function evaluate(expr) {
  const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true });
  if (r.exceptionDetails) throw new Error(JSON.stringify(r.exceptionDetails).slice(0, 400));
  return r.result.value;
}
async function shot(name) {
  const r = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(out, name), Buffer.from(r.data, "base64"));
}
const text = (sel) => evaluate(`(document.querySelector(${JSON.stringify(sel)})?.innerText || "").replace(/\\n/g, " | ")`);

const WEBCAM_STUB = `
  (() => {
    if (!navigator.mediaDevices) return;   // about:blank
    const c = document.createElement("canvas"); c.width = 1280; c.height = 960;
    const g = c.getContext("2d"); const img = new Image(); img.src = "/api/sample/Buliders.jpg";
    setInterval(() => { if (img.complete) g.drawImage(img, 0, 0, 1280, 960); }, 100);
    const stream = c.captureStream(10);
    Object.defineProperty(stream.getVideoTracks()[0], "label", { value: "Test camera (stub)" });
    navigator.mediaDevices.getUserMedia = async () => stream;
    navigator.mediaDevices.enumerateDevices = async () => [{ kind: "videoinput", deviceId: "stub", label: "Test camera (stub)" }];
  })();`;

try {
  let targets;
  for (let i = 0; i < 50; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); break; } catch { await sleep(200); } }
  ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener("open", r));
  ws.addEventListener("message", (m) => {
    const j = JSON.parse(m.data);
    if (j.id && pending.has(j.id)) { pending.get(j.id)(j.result || j.error || {}); pending.delete(j.id); }
    if (j.method === "Runtime.exceptionThrown") errors.push(j.params.exceptionDetails.exception?.description);
    if (j.method === "Runtime.consoleAPICalled" && j.params.type === "error") errors.push(j.params.args.map((a) => a.value).join(" "));
  });
  for (const m of ["Runtime.enable", "Page.enable", "DOM.enable"]) await send(m);
  await send("Emulation.setDeviceMetricsOverride", { width: 1366, height: 1000, deviceScaleFactor: 1, mobile: false });

  // Rates: frames sent for detection (/api/frame) and pictures drawn on the video canvas
  await send("Page.addScriptToEvaluateOnNewDocument", { source: RATE_PROBE });

  // ---- 1. video file ----
  if (videoFile) {
    await send("Page.navigate", { url: url + "#video" });
    await sleep(2500);
    console.log("video tab:", await evaluate("!document.querySelector('[data-view=video]').hidden"), "| hash", await evaluate("location.hash"));
    const doc = await send("DOM.getDocument", {});
    const node = await send("DOM.querySelector", { nodeId: doc.root.nodeId, selector: "#videoFile" });
    await send("DOM.setFileInputFiles", { nodeId: node.nodeId, files: [resolve(videoFile)] });
    for (let i = 0; i < 40; i++) { await sleep(500); if (await evaluate("document.getElementById('videoBadge').textContent === 'Finished'")) break; }
    console.log("video badge:", await text("#videoBadge"));
    console.log("video now:", await text("#videoNow"));
    console.log("video name:", await text("#videoName"));
    console.log("video rates:", await evaluate(RATES));
    await shot("1-video.png");
  }

  // ---- 2. webcam (stubbed) ----
  await send("Page.addScriptToEvaluateOnNewDocument", { source: WEBCAM_STUB });
  await send("Page.navigate", { url: "about:blank" }); await sleep(300);
  await send("Page.navigate", { url: url + "#webcam" });
  await sleep(9000);
  console.log("webcam hash:", await evaluate("location.hash"), "| name:", await text("#videoName"));
  console.log("webcam badge:", await text("#videoBadge"));
  console.log("webcam rates:", await evaluate(RATES));
  console.log("webcam now:", await text("#videoNow"));
  console.log("webcam error box:", await evaluate("document.getElementById('videoErr').hidden ? '(none)' : document.getElementById('videoErr').innerText"));
  console.log("feed after webcam:", (await text("#feed")).slice(0, 300));
  await shot("2-webcam.png");
  await evaluate("document.getElementById('videoStop').click()");

  // ---- 3. network camera ----
  if (rtsp) {
    await send("Page.navigate", { url: url + "#camera" });
    await sleep(2000);
    const connect = () => evaluate(`document.getElementById('streamSrc').value = ${JSON.stringify(rtsp)}; document.getElementById('streamStart').click()`);
    await connect();
    await sleep(6000);
    const err = await evaluate("document.getElementById('streamErr').hidden ? '' : document.getElementById('streamErr').innerText");
    if (err) {   // the test camera may be in one of its simulated drops: that is a connect error, by design
      console.log("camera connect error (retrying in 9 s):", err);
      await sleep(9000); await connect();
    }
    const states = [];
    let lostShot = false, liveShot = false;
    for (let i = 0; i < 100; i++) {
      await sleep(500);
      const badge = await text("#camBadge");
      if (!states.length || states[states.length - 1].badge !== badge) states.push({ t: (i + 1) / 2, badge });
      if (!liveShot && badge === "Live" && i > 8) { await shot("3-camera-live.png"); liveShot = true; }
      if (!lostShot && badge === "Signal lost") { await sleep(1500); await shot("4-camera-lost.png"); lostShot = true; }
    }
    console.log("camera badge timeline:", states.map((s) => `${s.t}s ${s.badge}`).join(" -> "));
    console.log("camera ok banner:", await evaluate("document.getElementById('camOk').hidden ? '(hidden)' : document.getElementById('camOk').innerText"));
    console.log("camera note:", await text("#camNote"));
    await shot("5-camera-end.png");
    await evaluate("document.getElementById('streamStop').click()");
  }
  await send("Page.navigate", { url: url + "#log" });
  await sleep(2000);
  console.log("log rows:", await evaluate("document.querySelectorAll('#logBody tr').length"));
  console.log("log first rows:", (await evaluate("[...document.querySelectorAll('#logBody tr')].slice(0,4).map(r => r.innerText.replace(/\\s+/g,' ')).join(' || ')")));
  await shot("6-log.png");
  console.log("page errors:", errors.length ? errors : "(none)");
} finally {
  try { ws?.close(); } catch {}
  proc.kill();
}
