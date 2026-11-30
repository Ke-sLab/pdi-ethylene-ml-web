/* 用 CDP 精确控制视口尺寸并截取整页图
 * 用法: node tools/shot.js <width> <height> <out.png> [url]
 */
'use strict';

const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const [w = '1440', h = '900', out = 'shot.png', url = 'http://127.0.0.1:8765/'] = process.argv.slice(2);
const EDGE = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 9355;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

(async () => {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'edge-shot-'));
  const edge = spawn(EDGE, ['--headless=new', '--no-sandbox', '--disable-gpu', '--hide-scrollbars',
    `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`, '--window-size=1200,900', url], { stdio: 'ignore' });

  let list;
  for (let i = 0; i < 60; i++) {
    try {
      const res = await fetch(`http://127.0.0.1:${PORT}/json/list`);
      if (res.ok) { list = await res.json(); break; }
    } catch (e) { /* wait */ }
    await sleep(250);
  }
  const page = list.find((t) => t.type === 'page' && !t.url.startsWith('devtools'));
  const ws = new WebSocket(page.webSocketDebuggerUrl);
  await new Promise((res) => ws.addEventListener('open', res, { once: true }));

  let id = 0;
  const pending = new Map();
  ws.addEventListener('message', (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg.result); pending.delete(msg.id); }
  });
  const send = (method, params = {}) => new Promise((res) => {
    const i = ++id;
    pending.set(i, res);
    ws.send(JSON.stringify({ id: i, method, params }));
  });
  const evaluate = async (expression) => {
    const r = await send('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    return r.result.value;
  };

  await send('Runtime.enable');
  await send('Page.enable');
  await send('Emulation.setDeviceMetricsOverride', {
    width: Number(w), height: Number(h), deviceScaleFactor: 2, mobile: Number(w) < 600,
  });

  // 等待示例预测完成
  for (let i = 0; i < 80; i++) {
    const ready = await evaluate("document.querySelector('#run-note') && document.querySelector('#run-note').textContent.indexOf('完成') >= 0");
    if (ready) break;
    await sleep(250);
  }
  await sleep(600);

  const full = await evaluate("Math.ceil(Math.max(document.documentElement.scrollHeight, document.body.scrollHeight))");
  const shot = await send('Page.captureScreenshot', {
    format: 'png',
    captureBeyondViewport: true,
    clip: { x: 0, y: 0, width: Number(w), height: Math.min(full, 12000), scale: 1 },
  });
  fs.writeFileSync(path.resolve(out), Buffer.from(shot.data, 'base64'));
  console.log(`已保存 ${out}（${w}×${Math.min(full, 12000)}）`);

  try { await send('Browser.close'); } catch (e) { /* ignore */ }
  edge.kill();
  await sleep(800);
  try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) { /* ignore */ }
})();
