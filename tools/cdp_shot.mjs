// 用 Edge 的 CDP 幫 Streamlit 頁面截圖（等真正渲染完才拍）
// 用法：node cdp_shot.mjs <url> <出圖路徑> [寬] [高] [等待毫秒]
import { spawn } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, w = "1440", h = "2200", wait = "9000"] = process.argv.slice(2);
const edge = "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe";
const profile = mkdtempSync(join(tmpdir(), "edge-shot-"));
const port = 9223;

const proc = spawn(edge, [
  "--headless=new", "--disable-gpu", "--hide-scrollbars", "--no-first-run",
  `--remote-debugging-port=${port}`, `--user-data-dir=${profile}`,
  `--window-size=${w},${h}`, "about:blank",
], { stdio: "ignore" });

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function getWs() {
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" });
      const j = await r.json();
      if (j.webSocketDebuggerUrl) return j.webSocketDebuggerUrl;
    } catch {}
    await sleep(300);
  }
  throw new Error("CDP 頁面 target 沒起來");
}

const ws = new WebSocket(await getWs());
await new Promise((res) => (ws.onopen = res));

let id = 0;
const pending = new Map();
ws.onmessage = (ev) => {
  const m = JSON.parse(ev.data);
  if (m.id && pending.has(m.id)) { pending.get(m.id)(m.result, m.error); pending.delete(m.id); }
};
const send = (method, params = {}) => new Promise((res) => {
  const i = ++id;
  pending.set(i, res);
  ws.send(JSON.stringify({ id: i, method, params }));
});
const sendOk = (method, params = {}) => new Promise((res, rej) => {
  const i = ++id;
  pending.set(i, (r, e) => (e ? rej(new Error(JSON.stringify(e))) : res(r)));
  ws.send(JSON.stringify({ id: i, method, params }));
});

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride",
  { width: +w, height: +h, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
await sleep(+wait);
await send("Runtime.evaluate", { expression: "window.scrollTo(0,0)" });
await sleep(400);
const dbg = await send("Runtime.evaluate", { returnByValue: true, expression:
  "JSON.stringify({iw: window.innerWidth, cw: document.documentElement.clientWidth, sx: window.scrollX, dpr: window.devicePixelRatio, sw: document.documentElement.scrollWidth})" });
console.log("layout", dbg && dbg.result && dbg.result.value);
let shot;
for (let k = 0; k < 5; k++) {
  try {
    shot = await sendOk("Page.captureScreenshot", { format: "png" });
    if (shot && shot.data) break;
  } catch (e) { console.log("截圖重試", k, String(e).slice(0, 120)); }
  await sleep(1500);
}
if (!shot || !shot.data) throw new Error("截圖失敗");
writeFileSync(out, Buffer.from(shot.data, "base64"));
console.log("寫出", out);
ws.close();
proc.kill();
setTimeout(() => { try { rmSync(profile, { recursive: true, force: true }); } catch {} process.exit(0); }, 800);
