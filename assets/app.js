/*!
 * 页面交互：文件上传 → 结构预览 → 条件输入 → 本地推理 → 结果与导出
 */
(function () {
  'use strict';

  const $ = (id) => document.getElementById(id);
  const STEPS = {
    temperature: 1,
    pressure: 1,
    reaction_time: 0.05,
    catalyst_amount_mmol: 0.0005,
    Al_to_metal_ratio: 100,
    solvent_volume_ml: 5,
    solvent_molar_mass: 0.01,
  };
  const META_LABELS = { 24: 'Cr', 26: 'Fe', 27: 'Co' };

  const state = {
    model: null,
    meta: null,
    structures: [],
    selectedId: null,
    running: false,
    viewer: null,
    counter: 0,
  };

  // ------------------------------------------------------------
  // 启动
  // ------------------------------------------------------------
  document.addEventListener('DOMContentLoaded', init);

  function init() {
    bindStaticEvents();

    const bundle = window.MODEL_BUNDLE;
    if (!window.PaiNN || !bundle) {
      $('loading-model').innerHTML = '<span style="color:#dc2626">模型文件加载失败：请确认 model/model-bundle.js 已随站点一起部署。</span>';
      return;
    }
    try {
      state.model = window.PaiNN.loadModel(bundle);
    } catch (err) {
      $('loading-model').innerHTML = `<span style="color:#dc2626">模型解码失败：${esc(err.message)}</span>`;
      return;
    }
    state.meta = state.model.meta;

    state.viewer = new window.MoleculeViewer($('viewer'));
    renderConditions();
    renderMethod();
    renderFooter();

    $('loading-model').hidden = true;
    $('run-note').textContent = '模型已就绪 · 单结构约 0.1–0.5 秒';

    loadExample(false);
    updateRunState();
  }

  function bindStaticEvents() {
    const dz = $('dropzone');
    const input = $('file-input');
    dz.addEventListener('click', () => input.click());
    dz.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); }
    });
    input.addEventListener('change', () => {
      if (input.files && input.files.length) handleFiles(input.files);
      input.value = '';
    });
    ['dragenter', 'dragover'].forEach((evt) => dz.addEventListener(evt, (e) => {
      e.preventDefault();
      dz.classList.add('dragover');
    }));
    ['dragleave', 'drop'].forEach((evt) => dz.addEventListener(evt, (e) => {
      e.preventDefault();
      if (evt === 'dragleave' && dz.contains(e.relatedTarget)) return;
      dz.classList.remove('dragover');
    }));
    dz.addEventListener('drop', (e) => {
      if (e.dataTransfer?.files?.length) handleFiles(e.dataTransfer.files);
    });

    $('example-btn').addEventListener('click', () => loadExample(true));
    $('run-btn').addEventListener('click', () => runPredictions({ scroll: true }));
    $('reset-btn').addEventListener('click', resetConditions);
    $('csv-btn').addEventListener('click', exportCSV);

    $('metal-select').addEventListener('change', () => { markStale(); if (state.selectedId) renderSelection(); });
    $('solvent-select').addEventListener('change', () => {
      const idx = Number($('solvent-select').value);
      const masses = state.meta.conditions.solvent.molar_mass || [];
      if (masses[idx] != null) setNumericField('solvent_molar_mass', masses[idx]);
      markStale();
    });
    $('co-select').addEventListener('change', markStale);

    $('cond-form').addEventListener('submit', (e) => e.preventDefault());
    $('cond-form').addEventListener('keydown', (e) => {
      if (e.key === 'Enter' && e.target.tagName === 'INPUT') {
        e.preventDefault();
        runPredictions({ scroll: true });
      }
    });
    $('file-strip').addEventListener('click', onFileStripClick);
    $('batch').addEventListener('click', onBatchClick);
  }

  // ------------------------------------------------------------
  // 条件表单
  // ------------------------------------------------------------
  function renderConditions() {
    const spec = state.meta.conditions.numeric;
    $('cond-grid').innerHTML = spec.map((s) => `
      <label class="field">
        <span class="field-label">${esc(s.label)}<span class="unit">${esc(s.unit)}</span></span>
        <input type="number" data-key="${s.key}" value="${s.default}" step="${STEPS[s.key] || 0.1}"
               inputmode="decimal" aria-label="${esc(s.label)}">
        <span class="field-hint" data-hint="${s.key}">训练范围 ${fmtRange(s.min)} – ${fmtRange(s.max)}</span>
      </label>`).join('');

    $('cond-grid').querySelectorAll('input').forEach((el) => {
      el.addEventListener('input', () => { validateField(el); markStale(); });
    });

    const co = state.meta.conditions.co_catalyst.labels;
    $('co-select').innerHTML = co.map((l, i) => `<option value="${i}">${esc(l)}</option>`).join('');
    $('co-select').value = String(state.meta.conditions.defaults.co_catalyst);

    const solv = state.meta.conditions.solvent.labels;
    $('solvent-select').innerHTML = solv.map((l, i) => `<option value="${i}">${esc(l)}</option>`).join('');
    $('solvent-select').value = String(state.meta.conditions.defaults.solvent);
    $('metal-select').value = 'auto';
  }

  function setNumericField(key, value) {
    const el = $('cond-grid').querySelector(`input[data-key="${key}"]`);
    if (!el) return;
    el.value = String(value);
    validateField(el);
  }

  function fmtRange(v) {
    const a = Math.abs(v);
    if (a === 0) return '0';
    let s;
    if (a >= 100) s = String(Math.round(v));
    else if (a >= 1) s = v.toFixed(2);
    else if (a >= 0.01) s = v.toFixed(4);
    else s = v.toPrecision(2);
    return s.indexOf('.') >= 0 ? s.replace(/0+$/, '').replace(/\.$/, '') : s;
  }

  function validateField(el) {
    const key = el.dataset.key;
    const spec = state.meta.conditions.numeric.find((s) => s.key === key);
    if (!spec) return true;
    const hint = $('cond-grid').querySelector(`[data-hint="${key}"]`);
    const v = Number(el.value);
    const bad = !Number.isFinite(v) || v < spec.min - 1e-12 || v > spec.max + 1e-12;
    el.classList.toggle('out-of-range', bad);
    if (hint) {
      hint.textContent = bad
        ? `⚠ 超出训练范围 ${fmtRange(spec.min)} – ${fmtRange(spec.max)}`
        : `训练范围 ${fmtRange(spec.min)} – ${fmtRange(spec.max)}`;
      hint.classList.toggle('warn', bad);
    }
    return !bad;
  }

  function resetConditions() {
    const spec = state.meta.conditions.numeric;
    spec.forEach((s) => setNumericField(s.key, s.default));
    $('metal-select').value = 'auto';
    $('co-select').value = String(state.meta.conditions.defaults.co_catalyst);
    $('solvent-select').value = String(state.meta.conditions.defaults.solvent);
    $('solvent-select').dispatchEvent(new Event('change'));
  }

  function readConditions() {
    const cond = {};
    state.meta.conditions.numeric.forEach((s) => {
      const el = $('cond-grid').querySelector(`input[data-key="${s.key}"]`);
      cond[s.key] = Number(el.value);
    });
    const metal = $('metal-select').value;
    cond.metal = metal === 'auto' ? null : Number(metal);
    cond.co_catalyst = Number($('co-select').value);
    cond.solvent = Number($('solvent-select').value);
    return cond;
  }

  function condIsValid(cond) {
    return state.meta.conditions.numeric.every((s) => Number.isFinite(cond[s.key]));
  }

  // ------------------------------------------------------------
  // 文件与结构
  // ------------------------------------------------------------
  async function handleFiles(fileList) {
    const files = Array.from(fileList);
    let lastAdded = null;
    for (const file of files) {
      let text = '';
      try {
        text = await readText(file);
      } catch (err) {
        addErrorStructure(file.name, '读取失败：' + (err.message || err));
        continue;
      }
      lastAdded = addStructure(file.name, text, { select: false });
    }
    if (lastAdded) selectStructure(lastAdded.id);
    updateRunState();
    // 上传后直接给出结果，减少一次点击；条件不完整时留给用户手动运行
    if (!state.running && condIsValid(readConditions())) {
      runPredictions({ scroll: false });
    }
  }

  function readText(file) {
    if (typeof file.text === 'function') return file.text();
    return new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(String(reader.result));
      reader.onerror = () => reject(reader.error || new Error('FileReader 失败'));
      reader.readAsText(file);
    });
  }

  function addStructure(name, text, opts) {
    const item = {
      id: ++state.counter,
      name,
      title: '',
      atoms: null,
      formula: '',
      metal: null,
      error: null,
      result: null,
    };
    try {
      const parsed = window.PaiNN.parseXYZ(text);
      item.title = parsed.title;
      item.atoms = parsed.atoms;
      item.formula = window.PaiNN.formula(parsed.atoms);
      item.metal = window.PaiNN.detectMetal(parsed.atoms);
      if (!parsed.atoms.length) throw new Error('未解析到任何原子');
    } catch (err) {
      item.error = err.message || String(err);
    }
    state.structures.push(item);
    renderFiles();
    if (opts && opts.select) selectStructure(item.id);
    updateRunState();
    return item;
  }

  function addErrorStructure(name, message) {
    state.structures.push({
      id: ++state.counter, name, atoms: null, error: message, result: null, metal: null, formula: '',
    });
    renderFiles();
    updateRunState();
  }

  function removeStructure(id) {
    const idx = state.structures.findIndex((s) => s.id === id);
    if (idx < 0) return;
    state.structures.splice(idx, 1);
    if (state.selectedId === id) {
      const next = state.structures[Math.min(idx, state.structures.length - 1)];
      state.selectedId = next ? next.id : null;
    }
    renderFiles();
    renderSelection();
    updateRunState();
  }

  function selectStructure(id) {
    state.selectedId = id;
    renderFiles();
    renderSelection();
  }

  function currentStructure() {
    return state.structures.find((s) => s.id === state.selectedId) || null;
  }

  function renderFiles() {
    const strip = $('file-strip');
    if (!state.structures.length) { strip.hidden = true; strip.innerHTML = ''; return; }
    strip.hidden = false;
    strip.innerHTML = state.structures.map((s) => {
      const cls = ['file-pill'];
      if (s.id === state.selectedId) cls.push('active');
      if (s.error) cls.push('error');
      return `<span class="${cls.join(' ')}" data-id="${s.id}" title="${esc(s.error || s.name)}">
        <span>${esc(shortName(s.name))}</span>
        <i class="x" data-remove="${s.id}" role="button" aria-label="移除">×</i>
      </span>`;
    }).join('');
  }

  function shortName(name) {
    return name.length > 34 ? name.slice(0, 31) + '…' : name;
  }

  function onFileStripClick(e) {
    const removeId = e.target.dataset && e.target.dataset.remove;
    if (removeId) {
      e.stopPropagation();
      removeStructure(Number(removeId));
      return;
    }
    const pill = e.target.closest('.file-pill');
    if (pill) selectStructure(Number(pill.dataset.id));
  }

  function renderSelection() {
    const s = currentStructure();
    if (!s) {
      state.viewer.setMolecule([]);
      $('fact-formula').textContent = '—';
      $('fact-atoms').textContent = '—';
      $('fact-metal').textContent = '—';
      $('fact-edges').textContent = '—';
      $('struct-error').hidden = true;
      $('viewer-badge').hidden = true;
      $('results').hidden = true;
      return;
    }

    $('struct-error').hidden = !s.error;
    if (s.error) $('struct-error').textContent = s.error;

    state.viewer.setMolecule(s.atoms || []);
    $('fact-formula').textContent = s.formula || '—';
    $('fact-atoms').textContent = s.atoms ? String(s.atoms.length) : '—';
    const forced = $('metal-select').value;
    const metalZ = forced === 'auto' ? s.metal : Number(forced);
    $('fact-metal').textContent = metalZ ? (META_LABELS[metalZ] || `Z=${metalZ}`) : '未识别';
    $('fact-edges').textContent = s.result ? String(s.result.edges) : '—';

    const badge = $('viewer-badge');
    if (s.atoms && s.result) {
      badge.hidden = false;
      badge.textContent = `${Math.max(1, Math.round(s.result.ms))} ms 本地推理`;
    } else if (s.atoms) {
      badge.hidden = false;
      badge.textContent = `${s.atoms.length} atoms`;
    } else {
      badge.hidden = true;
    }

    if (s.result) {
      $('results').hidden = false;
      renderResultCards(s);
      renderResultMeta(s);
      renderBatch();
    } else {
      $('results').hidden = true;
    }
  }

  // ------------------------------------------------------------
  // 预测
  // ------------------------------------------------------------
  async function runPredictions(opts) {
    if (state.running || !state.model) return;
    const cond = readConditions();
    if (!condIsValid(cond)) {
      $('run-note').textContent = '请先填写完整的反应条件';
      return;
    }
    const usable = state.structures.filter((s) => s.atoms && !s.error);
    if (!usable.length) {
      $('run-note').textContent = '请先上传一个 xyz 结构';
      return;
    }

    state.running = true;
    setRunning(true);
    $('run-note').style.color = '';
    const t0 = performance.now();
    let ok = 0;

    for (let i = 0; i < usable.length; i++) {
      const s = usable[i];
      $('run-note').textContent = `正在预测 ${i + 1} / ${usable.length} …`;
      await nextFrame();
      try {
        const metal = cond.metal || s.metal;
        if (!metal) throw new Error('结构中未识别到中心金属（Cr / Fe / Co），请在左侧选择金属');
        const res = window.PaiNN.predict(state.model, s.atoms, Object.assign({}, cond, { metal }));
        res.percentiles = window.PaiNN.percentiles(res, state.meta);
        res.metal = metal;
        res.cond = Object.assign({}, cond, { metal });
        s.result = res;
        s.error = s.error || null;
        ok++;
      } catch (err) {
        s.result = null;
        s.error = err.message || String(err);
      }
    }

    const elapsed = performance.now() - t0;
    state.running = false;
    setRunning(false);
    $('run-note').textContent = ok
      ? `完成 ${ok} 个结构 · 总耗时 ${elapsed.toFixed(0)} ms · 模型在本地运行`
      : '预测失败，请查看结构错误提示';

    renderSelection();
    renderFiles();
    if (opts && opts.scroll && ok) {
      $('results').scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  }

  function nextFrame() {
    return new Promise((resolve) => setTimeout(resolve, 16));
  }

  function setRunning(running) {
    const btn = $('run-btn');
    btn.disabled = running || !state.model;
    btn.querySelector('.btn-label').textContent = running ? '预测中…' : '开始预测';
    if (running) {
      if (!btn.querySelector('.spinner')) {
        const sp = document.createElement('span');
        sp.className = 'spinner';
        btn.insertBefore(sp, btn.firstChild);
      }
    } else {
      btn.querySelector('.spinner')?.remove();
    }
    updateRunState();
  }

  function updateRunState() {
    const has = state.structures.some((s) => s.atoms && !s.error);
    const btn = $('run-btn');
    if (!state.running) btn.disabled = !(state.model && has);
  }

  function markStale() {
    const note = $('run-note');
    if (!state.structures.some((s) => s.result)) return;
    note.textContent = '条件已修改 · 建议重新预测以更新结果';
    note.style.color = 'var(--warn)';
  }

  // ------------------------------------------------------------
  // 结果渲染
  // ------------------------------------------------------------
  function renderResultCards(s) {
    const r = s.result;
    const pct = r.percentiles || {};
    const A = Math.exp(r.lnA);
    const Mw = Math.exp(r.lnMw) / 1000;
    const Mn = Math.exp(r.lnMn) / 1000;
    const PDI = Math.exp(r.lnMw - r.lnMn);

    const cards = [
      {
        label: '催化活性', sym: 'A', value: fmtSci(A), unit: 'kg·mol⁻¹·h⁻¹',
        ln: `ln A = ${r.lnA.toFixed(4)}`, pct: pct.A, c1: '#4f46e5', c2: '#818cf8', foot: '相对训练集',
      },
      {
        label: '重均分子量', sym: 'Mw', value: fmtNumber(Mw), unit: 'kg/mol（kDa）',
        ln: `ln Mw = ${r.lnMw.toFixed(4)}`, pct: pct.Mw, c1: '#0ea5e9', c2: '#38bdf8', foot: '相对训练集',
      },
      {
        label: '数均分子量', sym: 'Mn', value: fmtNumber(Mn), unit: 'kg/mol（kDa）',
        ln: `ln Mn = ${r.lnMn.toFixed(4)}`, pct: pct.Mn, c1: '#059669', c2: '#34d399', foot: '相对训练集',
      },
      {
        label: '多分散性', sym: 'PDI', value: PDI.toFixed(2), unit: 'Mw / Mn',
        ln: `= exp(Δln) 导出`, pct: null, c1: '#d97706', c2: '#fbbf24', foot: 'Mw/Mn 比值',
      },
    ];

    $('result-cards').innerHTML = cards.map((c) => {
      const hasBar = c.pct != null;
      const p = hasBar ? Math.max(0, Math.min(100, c.pct)) : 0;
      return `<article class="result-card" style="--c1:${c.c1};--c2:${c.c2}">
        <div class="rc-head"><span class="rc-label">${c.label}</span><span class="rc-sym">${c.sym}</span></div>
        <div class="rc-value">${c.value}<span class="rc-unit">${c.unit}</span></div>
        <div class="rc-ln">${c.ln}</div>
        ${hasBar ? `<div class="rc-bar"><span class="fill" style="width:${p}%"></span><i style="left:${p}%"></i></div>
        <div class="rc-pct">${c.foot} P${Math.round(p)}</div>` : `<div class="rc-pct" style="margin-top:19px">${c.foot}</div>`}
      </article>`;
    }).join('');
  }

  function renderResultMeta(s) {
    const r = s.result;
    const c = r.cond;
    const parts = [
      `结构 <code>${esc(s.name)}</code>`,
      `${META_LABELS[r.metal] || 'Z=' + r.metal}`,
      `${r.atoms} 原子`,
      `${r.edges} 条边`,
      `推理 ${Math.max(1, Math.round(r.ms))} ms`,
      `条件 ${fmtNum(c.temperature)} °C / ${fmtNum(c.pressure)} bar / ${fmtNum(c.reaction_time)} h / Al·M⁻¹ ${fmtNum(c.Al_to_metal_ratio)}`,
    ];
    $('result-meta').innerHTML = parts.map((p) => `<span>${p}</span>`).join('<span class="meta-sep">·</span>');
    $('result-subtitle').textContent =
      `${shortName(s.name)} · ${META_LABELS[r.metal] || ''} 体系 · 对数空间预测，已换算为实验常用单位`;
  }

  function renderBatch() {
    const done = state.structures.filter((s) => s.result);
    const batch = $('batch');
    if (done.length <= 1) { batch.hidden = true; return; }
    batch.hidden = false;
    $('batch-count').textContent = `（${done.length} 个结构）`;
    const tbody = $('batch-table').querySelector('tbody');
    tbody.innerHTML = done.map((s) => {
      const r = s.result;
      return `<tr data-id="${s.id}" style="cursor:pointer">
        <td class="name" title="${esc(s.name)}">${esc(shortName(s.name))}</td>
        <td>${META_LABELS[r.metal] || r.metal}</td>
        <td>${r.atoms}</td>
        <td>${r.lnA.toFixed(3)}</td>
        <td>${fmtSci(Math.exp(r.lnA))}</td>
        <td>${r.lnMw.toFixed(3)}</td>
        <td>${fmtNumber(Math.exp(r.lnMw) / 1000)}</td>
        <td>${r.lnMn.toFixed(3)}</td>
        <td>${fmtNumber(Math.exp(r.lnMn) / 1000)}</td>
        <td>${Math.exp(r.lnMw - r.lnMn).toFixed(2)}</td>
      </tr>`;
    }).join('');
  }

  function onBatchClick(e) {
    const tr = e.target.closest('tr[data-id]');
    if (!tr) return;
    selectStructure(Number(tr.dataset.id));
  }

  // ------------------------------------------------------------
  // 导出
  // ------------------------------------------------------------
  function exportCSV() {
    const done = state.structures.filter((s) => s.result);
    if (!done.length) return;
    const head = ['name', 'metal', 'atoms', 'lnA', 'A_kg_mol_h', 'lnMw', 'Mw_kg_mol', 'lnMn', 'Mn_kg_mol', 'PDI',
      'temperature_C', 'pressure_bar', 'reaction_time_h', 'catalyst_mmol', 'Al_to_metal_ratio',
      'solvent_volume_mL', 'solvent_molar_mass', 'co_catalyst', 'solvent'];
    const rows = done.map((s) => {
      const r = s.result;
      const c = r.cond;
      const co = state.meta.conditions.co_catalyst.labels[c.co_catalyst];
      const solv = state.meta.conditions.solvent.labels[c.solvent];
      return [
        s.name, META_LABELS[r.metal] || r.metal, r.atoms,
        r.lnA.toFixed(6), Math.exp(r.lnA).toPrecision(8),
        r.lnMw.toFixed(6), (Math.exp(r.lnMw) / 1000).toPrecision(8),
        r.lnMn.toFixed(6), (Math.exp(r.lnMn) / 1000).toPrecision(8),
        Math.exp(r.lnMw - r.lnMn).toFixed(4),
        c.temperature, c.pressure, c.reaction_time, c.catalyst_amount_mmol, c.Al_to_metal_ratio,
        c.solvent_volume_ml, c.solvent_molar_mass, co, solv,
      ];
    });
    const csv = [head, ...rows].map((row) => row.map(csvCell).join(',')).join('\r\n');
    const blob = new Blob(['\ufeff' + csv], { type: 'text/csv;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `painn-predictions-${timestamp()}.csv`;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function csvCell(v) {
    const s = String(v ?? '');
    return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  }

  function timestamp() {
    const d = new Date();
    const p = (n) => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}`;
  }

  // ------------------------------------------------------------
  // 说明区
  // ------------------------------------------------------------
  function renderMethod() {
    const m = state.meta.model;
    $('arch-list').innerHTML = [
      ['编码器', `${m.arch} · ${m.num_layers} 层`],
      ['隐藏维度', String(m.hidden)],
      ['径向基', `Bessel × ${m.n_rbf}`],
      ['截断半径', `${m.cutoff} Å`],
      ['池化', m.pooling],
      ['条件维度', '14'],
      ['融合 / MLP', `${m.fusion_dim} → ${m.mlp.join(' → ')}`],
      ['参数量', m.params.toLocaleString('en-US')],
    ].map(([k, v]) => `<li><span>${k}</span><b>${v}</b></li>`).join('');

    const num = state.meta.conditions.numeric;
    const items = num.map((s) => `<li><span>${esc(s.label)}</span><b>${fmtRange(s.min)}–${fmtRange(s.max)} ${esc(s.unit)}</b></li>`);
    items.push(`<li><span>中心金属</span><b>Cr / Fe / Co</b></li>`);
    items.push(`<li><span>助催化剂</span><b>${state.meta.conditions.co_catalyst.labels.join(' / ')}</b></li>`);
    items.push(`<li><span>溶剂</span><b>${state.meta.conditions.solvent.labels.length} 类</b></li>`);
    $('cond-list').innerHTML = items.join('');

    const metrics = state.meta.metrics || {};
    const rows = [['A', '活性'], ['Mw', 'Mw'], ['Mn', 'Mn']].map(([key, label]) => {
      const v = metrics[key];
      if (!v) return '';
      return `<tr><td>${label}</td><td class="r2">${v.r2.toFixed(3)}</td><td>${v.rmse.toFixed(3)}</td><td>${v.mae.toFixed(3)}</td></tr>`;
    }).join('');
    $('metric-table').querySelector('tbody').innerHTML = rows;
    $('metric-note').textContent = '论文表 2 报告 R² = 0.860 / 0.919 / 0.905；此处为随站点发布的同一权重在测试集上的复算值。';
  }

  function renderFooter() {
    const m = state.meta.model;
    $('footer-version').textContent = `${m.arch} · ${m.params.toLocaleString('en-US')} 参数 · ${m.checkpoint}`;
  }

  // ------------------------------------------------------------
  // 示例
  // ------------------------------------------------------------
  function loadExample(runNow) {
    const data = window.EXAMPLES || {};
    const names = Object.keys(data);
    if (!names.length) return;
    const label = names[0];
    const existing = state.structures.find((s) => s.name === label);
    if (existing) {
      selectStructure(existing.id);
      if (runNow && !existing.result) runPredictions({ scroll: false });
      return;
    }
    const item = addStructure(label, data[label], { select: true });
    item.isExample = true;
    if (runNow) runPredictions({ scroll: false });
    else setTimeout(() => runPredictions({ scroll: false }), 120);
  }

  // ------------------------------------------------------------
  // 格式化
  // ------------------------------------------------------------
  function fmtSci(x) {
    if (!Number.isFinite(x)) return '—';
    const ax = Math.abs(x);
    if (ax === 0) return '0';
    if (ax >= 1e4 || ax < 1e-2) {
      const exp = Math.floor(Math.log10(ax));
      const mant = x / Math.pow(10, exp);
      return `${mant.toFixed(2)}×10<sup>${exp}</sup>`;
    }
    if (ax >= 1000) return x.toLocaleString('en-US', { maximumFractionDigits: 0 });
    if (ax >= 100) return x.toFixed(0);
    if (ax >= 10) return x.toFixed(1);
    return x.toFixed(2);
  }

  function fmtNumber(x) {
    if (!Number.isFinite(x)) return '—';
    const ax = Math.abs(x);
    if (ax >= 1e4) return fmtSci(x);
    if (ax >= 1000) return x.toLocaleString('en-US', { maximumFractionDigits: 0 });
    if (ax >= 100) return x.toFixed(0);
    if (ax >= 10) return x.toFixed(1);
    return x.toFixed(2);
  }

  function fmtNum(x) {
    const n = Number(x);
    if (!Number.isFinite(n)) return '—';
    if (Math.abs(n) >= 100) return n.toFixed(0);
    if (Math.abs(n) >= 1) return String(Number(n.toFixed(2)));
    return String(Number(n.toPrecision(3)));
  }

  function esc(s) {
    return String(s ?? '').replace(/[&<>"']/g, (c) => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
    }[c]));
  }
})();
