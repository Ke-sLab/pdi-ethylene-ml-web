/* 端到端交互测试（Edge + CDP，无第三方依赖）
 * 运行: node tools/e2e.js [url]
 * 需要本机 Edge，可先用 python -m http.server 启动站点。
 */
'use strict';

const { spawn } = require('child_process');
const fs = require('fs');
const os = require('os');
const path = require('path');

const URL_UNDER_TEST = process.argv[2] || 'http://127.0.0.1:8765/';
const EDGE = process.env.EDGE_PATH || 'C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe';
const PORT = 9333;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function fetchJson(url, tries = 40) {
  for (let i = 0; i < tries; i++) {
    try {
      const res = await fetch(url);
      if (res.ok) return await res.json();
    } catch (e) { /* 尚未启动 */ }
    await sleep(250);
  }
  throw new Error('无法连接 CDP: ' + url);
}

class Cdp {
  constructor(ws) {
    this.ws = ws;
    this.id = 0;
    this.pending = new Map();
    this.events = [];
    ws.addEventListener('message', (ev) => {
      const msg = JSON.parse(ev.data);
      if (msg.id && this.pending.has(msg.id)) {
        const { resolve, reject } = this.pending.get(msg.id);
        this.pending.delete(msg.id);
        if (msg.error) reject(new Error(JSON.stringify(msg.error)));
        else resolve(msg.result);
      } else if (msg.method) {
        this.events.push(msg);
      }
    });
  }

  send(method, params = {}) {
    const id = ++this.id;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.ws.send(JSON.stringify({ id, method, params }));
      setTimeout(() => {
        if (this.pending.has(id)) {
          this.pending.delete(id);
          reject(new Error('CDP 超时: ' + method));
        }
      }, 30000);
    });
  }

  async eval(expression) {
    const out = await this.send('Runtime.evaluate', {
      expression, awaitPromise: true, returnByValue: true,
    });
    if (out.exceptionDetails) {
      throw new Error('页面异常: ' + (out.exceptionDetails.exception?.description || out.exceptionDetails.text));
    }
    return out.result.value;
  }

  async waitFor(expression, timeout = 20000, label = expression) {
    const t0 = Date.now();
    while (Date.now() - t0 < timeout) {
      try {
        if (await this.eval(expression)) return true;
      } catch (e) { /* 页面尚未就绪 */ }
      await sleep(200);
    }
    throw new Error('等待超时: ' + label);
  }
}

async function main() {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'painn-e2e-'));
  const edge = spawn(EDGE, [
    '--headless=new', '--no-sandbox', '--disable-gpu', '--hide-scrollbars',
    `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
    '--window-size=1440,1200', URL_UNDER_TEST,
  ], { stdio: 'ignore' });

  let cdp;
  const results = [];
  const check = (name, ok, detail = '') => {
    results.push({ name, ok, detail });
    console.log(`${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? '  — ' + detail : ''}`);
  };

  try {
    const list = await fetchJson(`http://127.0.0.1:${PORT}/json/list`);
    const page = list.find((t) => t.type === 'page' && t.url.startsWith('http'));
    if (!page) throw new Error('找不到页面 target');

    const ws = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((resolve, reject) => {
      ws.addEventListener('open', resolve, { once: true });
      ws.addEventListener('error', reject, { once: true });
    });
    cdp = new Cdp(ws);
    await cdp.send('Runtime.enable');
    await cdp.send('Log.enable');

    // 1. 模型加载 + 示例自动预测
    await cdp.waitFor("document.querySelector('#run-note').textContent.indexOf('完成') >= 0", 30000, '示例预测完成');
    const cardCount = await cdp.eval("document.querySelectorAll('#result-cards .result-card').length");
    check('示例结构自动预测并渲染 4 张结果卡', cardCount === 4, `count=${cardCount}`);

    const firstA = await cdp.eval("document.querySelector('#result-cards .rc-value').textContent.trim()");
    check('结果卡显示活性数值', /\d/.test(firstA), firstA);

    // 2. 上传第二个结构（Fe 示例），验证批量表格
    await cdp.eval(`(() => {
      const dt = new DataTransfer();
      dt.items.add(new File([window.EXAMPLES[1].xyz], 'Fe-demo.xyz', { type: 'text/plain' }));
      const input = document.getElementById('file-input');
      input.files = dt.files;
      input.dispatchEvent(new Event('change'));
      return true;
    })()`);
    await cdp.waitFor("document.querySelectorAll('#batch-table tbody tr').length === 2", 15000, '批量表格 2 行');
    const batchRows = await cdp.eval("document.querySelectorAll('#batch-table tbody tr').length");
    check('多文件上传后出现批量结果表', batchRows === 2, `rows=${batchRows}`);

    const metals = await cdp.eval("[...document.querySelectorAll('#batch-table tbody tr td:nth-child(2)')].map(td => td.textContent.trim()).join(',')");
    check('每个结构自动识别金属', metals === 'Co,Fe', metals);

    // 3. 修改条件后重新预测，结果应变化
    const before = await cdp.eval("document.querySelector('#result-cards .rc-value').textContent.trim()");
    await cdp.eval(`(() => {
      const el = document.querySelector('#cond-grid input[data-key="temperature"]');
      el.value = '90';
      el.dispatchEvent(new Event('input', { bubbles: true }));
      document.getElementById('run-btn').click();
      return true;
    })()`);
    await cdp.waitFor("document.querySelector('#run-note').textContent.indexOf('完成') >= 0", 30000, '重新预测完成');
    await sleep(300);
    const after = await cdp.eval("document.querySelector('#result-cards .rc-value').textContent.trim()");
    check('温度变化后预测值改变', before !== after, `${before} → ${after}`);

    // 4. 越界输入提示
    const outOfRange = await cdp.eval(`(() => {
      const el = document.querySelector('#cond-grid input[data-key="temperature"]');
      el.value = '500';
      el.dispatchEvent(new Event('input', { bubbles: true }));
      return el.classList.contains('out-of-range') && document.querySelector('[data-hint="temperature"]').textContent.indexOf('超出') >= 0;
    })()`);
    check('超出训练范围时给出提示', outOfRange === true);

    // 5. 删除结构
    await cdp.eval(`(() => {
      const pill = document.querySelectorAll('#file-strip .file-pill')[1];
      pill.querySelector('.x').click();
      return true;
    })()`);
    const remaining = await cdp.eval("document.querySelectorAll('#file-strip .file-pill').length");
    const batchHidden = await cdp.eval("document.getElementById('batch').hidden");
    check('移除结构后批量表收起', remaining === 1 && batchHidden === true, `pills=${remaining}, hidden=${batchHidden}`);

    // 6. CSV 按钮存在
    const csvOk = await cdp.eval("!!document.getElementById('csv-btn')");
    check('CSV 导出按钮可用', csvOk === true);

    // 7. 中英文切换
    const tempBefore = await cdp.eval("document.querySelector('#cond-grid input[data-key=\"temperature\"]').value");
    await cdp.eval("document.querySelector('.lang-btn[data-lang=\"en\"]').click(); true");
    await cdp.waitFor("document.documentElement.lang === 'en'", 8000, '切换到英文');
    const en = await cdp.eval(`(() => {
      const cond = document.querySelector('#cond-grid .field-label');
      const card = document.querySelector('#result-cards .rc-label');
      return {
        cond: cond ? cond.textContent : '',
        card: card ? card.textContent : '',
        note: document.querySelector('#run-note').textContent,
        title: document.title,
        stored: localStorage.getItem('painn-lang'),
        pressed: document.querySelector('.lang-btn[data-lang="en"]').getAttribute('aria-pressed'),
        temp: document.querySelector('#cond-grid input[data-key="temperature"]').value,
      };
    })()`);
    check('切换到英文后表单标签更新', en.cond.indexOf('Temperature') >= 0, en.cond);
    check('切换到英文后结果卡更新', en.card.indexOf('Activity') >= 0, en.card);
    check('切换语言保留用户输入', en.temp === tempBefore, `${tempBefore} → ${en.temp}`);
    check('语言选择写入 localStorage', en.stored === 'en', String(en.stored));
    check('切换按钮状态正确', en.pressed === 'true');

    await cdp.eval("document.querySelector('.lang-btn[data-lang=\"zh\"]').click(); true");
    await cdp.waitFor("document.documentElement.lang === 'zh-CN'", 8000, '切换回中文');
    const zhCond = await cdp.eval("document.querySelector('#cond-grid .field-label').textContent");
    check('切回中文', zhCond.indexOf('温度') >= 0, zhCond);

    // 8. 控制台错误
    const errors = cdp.events
      .filter((e) => e.method === 'Runtime.exceptionThrown' ||
        (e.method === 'Log.entryAdded' && e.params.entry.level === 'error'))
      .map((e) => (e.params.exceptionDetails?.text || e.params.entry?.text || ''));
    check('无运行时错误', errors.length === 0, errors.slice(0, 3).join(' | '));

    // 截图留存
    const shot = await cdp.send('Page.captureScreenshot', { format: 'png' });
    fs.writeFileSync(path.join(__dirname, 'e2e-final.png'), Buffer.from(shot.data, 'base64'));
  } finally {
    try { await cdp?.send('Browser.close'); } catch (e) { /* ignore */ }
    edge.kill();
    await sleep(400);
    try { fs.rmSync(profile, { recursive: true, force: true }); } catch (e) { /* ignore */ }
  }

  const failed = results.filter((r) => !r.ok);
  console.log(`\n${results.length - failed.length}/${results.length} 项通过`);
  if (failed.length) process.exit(1);
}

main().catch((err) => {
  console.error('E2E 失败:', err.message);
  process.exit(1);
});
