/*!
 * PaiNN 浏览器推理引擎
 * ------------------------------------------------------------------
 * 纯 JavaScript 复刻论文中的 PaiNN 多任务模型：
 *   原子嵌入 → 4×[消息传递 + 更新] → mean/sum/attention 池化
 *   → 与 14 维反应条件拼接 → 融合层 + MLP → 3 个预测头
 *
 * 该文件不依赖任何第三方库；权重由 model/model-bundle.js 提供。
 */
(function (global) {
  'use strict';

  // ---------------------------------------------------------------
  // 本地化文案（错误提示）
  // ---------------------------------------------------------------
  let locale = 'zh';

  const MESSAGES = {
    zh: {
      noBundle: '模型数据缺失',
      notText: '文件内容不是文本',
      empty: '文件为空',
      firstLine: '第一行应为原子数，未找到有效数字',
      truncated: '原子数声明为 {n}，但文件提前结束（读到 {got} 个原子）',
      badLine: '第 {line} 行格式错误：需要“元素 x y z”',
      badElement: '无法识别的元素：“{token}”（第 {line} 行）',
      badCoord: '第 {line} 行坐标不是有效数字',
      badNumber: '“{field}”不是有效数字',
      noEdges: '结构中没有小于 5 Å 的原子对，无法构建图',
      tooHeavy: '元素 {symbol}（Z={z}）超出模型可编码范围',
    },
    en: {
      noBundle: 'Model data is missing',
      notText: 'File content is not text',
      empty: 'The file is empty',
      firstLine: 'The first line must contain the atom count',
      truncated: 'Expected {n} atoms but the file ended after {got}',
      badLine: 'Line {line}: expected "element x y z"',
      badElement: 'Unknown element "{token}" on line {line}',
      badCoord: 'Line {line}: coordinates are not numbers',
      badNumber: '"{field}" is not a valid number',
      noEdges: 'No atom pairs within 5 Å — cannot build a graph',
      tooHeavy: 'Element {symbol} (Z={z}) is outside the model embedding range',
    },
  };

  function msg(key, vars) {
    const table = MESSAGES[locale] || MESSAGES.zh;
    let out = table[key] != null ? table[key] : MESSAGES.zh[key];
    if (out == null) out = key;
    if (vars) out = out.replace(/\{(\w+)\}/g, (m, k) => (vars[k] != null ? String(vars[k]) : m));
    return out;
  }

  function setLocale(next) {
    locale = MESSAGES[next] ? next : 'zh';
  }

  // ---------------------------------------------------------------
  // 元素表
  // ---------------------------------------------------------------
  const SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr ' +
    'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn ' +
    'Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split(' ');

  const Z_BY_SYMBOL = Object.create(null);
  SYMBOLS.forEach((sym, i) => { Z_BY_SYMBOL[sym.toLowerCase()] = i + 1; });

  const METAL_LABELS = { 24: 'Cr', 26: 'Fe', 27: 'Co' };
  const METAL_COLORS = { 24: '#7c5cff', 26: '#e2582b', 27: '#1f7ae0' };

  // 这些维度由 model-bundle 的 meta 覆盖（loadModel 时更新），便于替换权重
  let MAX_EMBEDDING = 86; // 训练时 nn.Embedding(86, 64)
  let CUTOFF = 5.0;
  let NRBF = 20;
  let H = 64;             // 隐藏维度
  const BN_EPS = 1e-5;

  // ---------------------------------------------------------------
  // 小工具
  // ---------------------------------------------------------------
  function silu(x) { return x / (1 + Math.exp(-x)); }

  function bnApply(x, w, b, mean, variance, out) {
    const n = x.length;
    for (let i = 0; i < n; i++) {
      out[i] = (x[i] - mean[i]) / Math.sqrt(variance[i] + BN_EPS) * w[i] + b[i];
    }
    return out;
  }

  /** y = x · Wᵀ + b，W 形状 [outDim, inDim]（与 PyTorch Linear 一致） */
  function linear(x, inDim, W, outDim, b, out) {
    for (let o = 0; o < outDim; o++) {
      let acc = b ? b[o] : 0;
      const row = o * inDim;
      for (let i = 0; i < inDim; i++) acc += x[i] * W[row + i];
      out[o] = acc;
    }
    return out;
  }

  function reluInPlace(x) {
    for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
    return x;
  }

  // ---------------------------------------------------------------
  // 权重包解码
  // ---------------------------------------------------------------
  function decodeBase64(b64) {
    if (typeof atob === 'function') {
      const bin = atob(b64);
      const bytes = new Uint8Array(bin.length);
      for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
      return bytes;
    }
    // Node 环境
    const buf = Buffer.from(b64, 'base64');
    return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  }

  /**
   * 把 MODEL_BUNDLE 解码成 { meta, T }，T 为 名称 → Float32Array 视图 的字典。
   * 视图与共享缓冲区共用内存，不额外拷贝。
   */
  function loadModel(bundle) {
    if (!bundle || !bundle.weights) throw new Error(msg('noBundle'));
    const bytes = decodeBase64(bundle.weights);
    const buffer = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
    const flat = new Float32Array(buffer);
    const T = Object.create(null);
    for (const t of bundle.tensors) {
      T[t.name] = flat.subarray(t.offset, t.offset + t.size);
    }
    const m = bundle.meta && bundle.meta.model ? bundle.meta.model : {};
    if (m.hidden) H = m.hidden;
    if (m.n_rbf) NRBF = m.n_rbf;
    if (m.cutoff) CUTOFF = m.cutoff;
    if (m.num_embeddings) MAX_EMBEDDING = m.num_embeddings;
    return { meta: bundle.meta, T, params: flat.length };
  }

  // ---------------------------------------------------------------
  // XYZ 解析
  // ---------------------------------------------------------------
  /**
   * 解析 xyz / 扩展 xyz 文本。支持元素符号或原子序数，忽略多余列与晶格信息。
   * @returns {{title:string, atoms:Array<{symbol:string,z:number,x:number,y:number,zc:number}>}}
   */
  function parseXYZ(text) {
    if (typeof text !== 'string') throw new Error(msg('notText'));
    const lines = text.replace(/^\uFEFF/, '').replace(/\r\n?/g, '\n').split('\n');
    let cursor = 0;
    while (cursor < lines.length && lines[cursor].trim() === '') cursor++;
    if (cursor >= lines.length) throw new Error(msg('empty'));

    const countToken = lines[cursor].trim().split(/\s+/)[0];
    const nAtoms = parseInt(countToken, 10);
    if (!Number.isFinite(nAtoms) || nAtoms <= 0) {
      throw new Error(msg('firstLine'));
    }
    const title = (lines[cursor + 1] || '').trim();
    cursor += 2;

    const atoms = [];
    while (atoms.length < nAtoms) {
      if (cursor >= lines.length) {
        throw new Error(msg('truncated', { n: nAtoms, got: atoms.length }));
      }
      const raw = lines[cursor++];
      const line = raw.trim();
      if (!line || line.startsWith('#')) continue;
      const parts = line.split(/\s+/);
      if (parts.length < 4) {
        throw new Error(msg('badLine', { line: cursor }));
      }
      const token = parts[0];
      let z;
      let symbol;
      if (/^\d+$/.test(token)) {
        z = parseInt(token, 10);
        symbol = SYMBOLS[z - 1] || `Z${z}`;
      } else {
        const key = token.replace(/[^A-Za-z]/g, '').toLowerCase();
        z = Z_BY_SYMBOL[key];
        symbol = z ? SYMBOLS[z - 1] : token;
      }
      if (!z) throw new Error(msg('badElement', { token, line: cursor }));
      const x = parseFloat(parts[1]);
      const y = parseFloat(parts[2]);
      const zc = parseFloat(parts[3]);
      if (!Number.isFinite(x) || !Number.isFinite(y) || !Number.isFinite(zc)) {
        throw new Error(msg('badCoord', { line: cursor }));
      }
      atoms.push({ symbol, z, x, y, zc });
    }
    return { title, atoms };
  }

  /** 化学式（Hill 顺序，C/H 优先） */
  function formula(atoms) {
    const counts = new Map();
    for (const a of atoms) counts.set(a.symbol, (counts.get(a.symbol) || 0) + 1);
    const keys = [...counts.keys()].sort((a, b) => {
      if (a === 'C') return -1;
      if (b === 'C') return 1;
      if (a === 'H') return -1;
      if (b === 'H') return 1;
      return a.localeCompare(b);
    });
    return keys.map((k) => k + (counts.get(k) > 1 ? counts.get(k) : '')).join('');
  }

  /** 找出结构中的中心金属（Cr / Fe / Co 优先，其次其它过渡金属） */
  function detectMetal(atoms) {
    const known = atoms.filter((a) => METAL_LABELS[a.z]);
    if (known.length) return known[0].z;
    const transition = atoms.filter((a) => a.z >= 21 && a.z <= 30 && a.z !== 30);
    return transition.length ? transition[0].z : null;
  }

  // ---------------------------------------------------------------
  // 条件 → 14 维特征
  // ---------------------------------------------------------------
  function buildFeatures(meta, conditions) {
    const spec = meta.conditions.numeric;
    const coLabels = meta.conditions.co_catalyst.labels;
    const solvLabels = meta.conditions.solvent.labels;
    const features = new Float32Array(7 + 1 + coLabels.length + solvLabels.length);

    for (let i = 0; i < spec.length; i++) {
      const s = spec[i];
      const value = Number(conditions[s.key]);
      if (!Number.isFinite(value)) throw new Error(msg('badNumber', { field: locale === 'en' ? s.key : s.label }));
      const range = s.max - s.min || 1;
      features[i] = (value - s.min) / range;
    }

    features[7] = Number(conditions.metal);
    const co = Number(conditions.co_catalyst);
    const solvent = Number(conditions.solvent);
    for (let i = 0; i < coLabels.length; i++) features[8 + i] = i === co ? 1 : 0;
    for (let i = 0; i < solvLabels.length; i++) features[8 + coLabels.length + i] = i === solvent ? 1 : 0;
    return features;
  }

  // ---------------------------------------------------------------
  // 图构建
  // ---------------------------------------------------------------
  /**
   * 复刻训练时的建图方式。关键细节：原代码用 `torch.cdist` 生成距离矩阵并用
   * `distances > 0` 去掉自环；而 float32 的 cdist 走“‖a‖²+‖b‖²-2a·b”路径，
   * 对角线会残留 ~1e-3 的伪距离，使约 9% 的原子被当作自环保留下来（边向量为 0）。
   * 模型正是在这种图上训练的，因此这里按 float32 逐步重现该残差。
   */
  function f32(v) { return Math.fround(v); }

  function buildGraph(atoms) {
    const n = atoms.length;
    const xs = new Float32Array(n);
    const ys = new Float32Array(n);
    const zs = new Float32Array(n);
    const norm2 = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      xs[i] = f32(atoms[i].x);
      ys[i] = f32(atoms[i].y);
      zs[i] = f32(atoms[i].zc);
      const sx = f32(xs[i] * xs[i]);
      const sy = f32(ys[i] * ys[i]);
      const sz = f32(zs[i] * zs[i]);
      norm2[i] = f32(f32(sx + sy) + sz);
    }

    const ei = [];
    const ej = [];
    const dxs = [];
    const dys = [];
    const dzs = [];
    const dists = [];
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        // g = x_i · x_j，按 FMA 链累加（与 BLAS K=3 的行为一致）
        let g = f32(xs[i] * xs[j]);
        g = f32(ys[i] * ys[j] + g);
        g = f32(zs[i] * zs[j] + g);
        const d2 = f32(f32(norm2[i] + norm2[j]) - f32(2 * g));
        if (!(d2 > 0)) continue;
        const dc = Math.sqrt(d2);
        if (dc >= CUTOFF) continue;

        const vx = f32(xs[i] - xs[j]);
        const vy = f32(ys[i] - ys[j]);
        const vz = f32(zs[i] - zs[j]);
        const d = Math.sqrt(f32(f32(f32(vx * vx) + f32(vy * vy)) + f32(vz * vz)));
        ei.push(i); ej.push(j);
        dxs.push(vx); dys.push(vy); dzs.push(vz);
        dists.push(d);
      }
    }
    return {
      n,
      E: ei.length,
      ei: Int32Array.from(ei),
      ej: Int32Array.from(ej),
      dx: Float32Array.from(dxs),
      dy: Float32Array.from(dys),
      dz: Float32Array.from(dzs),
      dist: Float32Array.from(dists),
    };
  }

  // ---------------------------------------------------------------
  // 主推理
  // ---------------------------------------------------------------
  /**
   * @param {{meta:object,T:object}} model  loadModel 的返回值
   * @param {Array} atoms                     parseXYZ 的 atoms
   * @param {object} conditions               温度/压力/... + metal/co_catalyst/solvent
   */
  function predict(model, atoms, conditions, options) {
    const t0 = (typeof performance !== 'undefined' ? performance : Date).now();
    const { T, meta } = model;
    const dbg = options && options.debug;
    const features = buildFeatures(meta, conditions);
    const graph = buildGraph(atoms);
    const { n, E, ei, ej, dx, dy, dz, dist } = graph;
    if (E === 0) throw new Error(msg('noEdges'));

    for (const a of atoms) {
      if (a.z >= MAX_EMBEDDING) throw new Error(msg('tooHeavy', { symbol: a.symbol, z: a.z }));
    }

    // ---- 逐边常量：RBF、截断、单位方向
    const freqs = T['msg0.freqs'];       // 各层共享同一组频率
    const rbf = new Float32Array(E * NRBF);
    const cut = new Float32Array(E);
    const ux = new Float32Array(E);
    const uy = new Float32Array(E);
    const uz = new Float32Array(E);
    for (let e = 0; e < E; e++) {
      const d = dist[e];
      const base = e * NRBF;
      if (d === 0) {
        // 自环（cdist 残差保留下来的伪边）：RBF 为 0（sin(0)/1），截断为 1，方向为 0
        cut[e] = 1;
        ux[e] = 0; uy[e] = 0; uz[e] = 0;
        for (let r = 0; r < NRBF; r++) rbf[base + r] = 0;
        continue;
      }
      const inv = 1 / d;
      // 原模型: edge_index[0]=source(row), edge_index[1]=target(col)，消息由 row 流向 col，
      // edge_vec = pos[row] - pos[col]。图含双向边，把每条边按相反方向使用（source=col,
      // target=row）得到的消息集合完全相同，因此这里聚合到 ei=row，方向取 pos[col]-pos[row]。
      ux[e] = -dx[e] * inv;
      uy[e] = -dy[e] * inv;
      uz[e] = -dz[e] * inv;
      for (let r = 0; r < NRBF; r++) rbf[base + r] = Math.sin(freqs[r] * d) * inv;
      cut[e] = 0.5 * (Math.cos((d * Math.PI) / CUTOFF) + 1);
    }

    // ---- 初始标量/矢量特征
    const s = new Float32Array(n * H);
    const v = new Float32Array(n * H * 3);
    const emb = T.emb;
    for (let i = 0; i < n; i++) {
      const row = atoms[i].z * H;
      s.set(emb.subarray(row, row + H), i * H);
    }

    const ds = new Float32Array(n * H);
    const dv = new Float32Array(n * H * 3);
    const dsu = new Float32Array(n * H);
    const dvu = new Float32Array(n * H * 3);
    const phi = new Float32Array(3 * H);
    const w = new Float32Array(3 * H);
    const tmp = new Float32Array(3 * H);

    if (dbg) dbg.s0 = Float32Array.from(s);

    // 复用的临时数组
    const lin1 = new Float32Array(H);
    const act = new Float32Array(H);
    const updS = new Float32Array(H);
    const uVec = new Float32Array(H * 3);
    const vVec = new Float32Array(H * 3);
    const uv = new Float32Array(H);
    const nv = new Float32Array(H);
    const cat = new Float32Array(2 * H);
    const mid = new Float32Array(3 * H);

    for (let layer = 0; layer < meta.model.num_layers; layer++) {
      const p = `msg${layer}.`;
      const q = `upd${layer}.`;
      const W1 = T[p + 'l1.w'], B1 = T[p + 'l1.b'];
      const W2 = T[p + 'l2.w'], B2 = T[p + 'l2.b'];
      const WR = T[p + 'rbf.w'], BR = T[p + 'rbf.b'];

      ds.fill(0);
      dv.fill(0);

      // ---- 逐边计算消息并散射累加
      for (let e = 0; e < E; e++) {
        const j = ej[e];
        const i = ei[e];
        const base = e * NRBF;
        const ce = cut[e];

        // W = (rbf · Wrbf + b) * cutoff
        for (let o = 0; o < 3 * H; o++) {
          let acc2 = BR[o];
          const row = o * NRBF;
          for (let r = 0; r < NRBF; r++) acc2 += rbf[base + r] * WR[row + r];
          w[o] = acc2 * ce;
        }

        // phi = lin2(silu(lin1(s_j)))
        for (let o = 0; o < H; o++) {
          let acc2 = B1[o];
          const row = o * H;
          for (let k = 0; k < H; k++) acc2 += s[j * H + k] * W1[row + k];
          lin1[o] = acc2;
        }
        for (let o = 0; o < H; o++) act[o] = silu(lin1[o]);
        for (let o = 0; o < 3 * H; o++) {
          let acc2 = B2[o];
          const row = o * H;
          for (let k = 0; k < H; k++) acc2 += act[k] * W2[row + k];
          phi[o] = acc2;
        }

        // 标量消息 + 矢量消息
        const si = i * H;
        const vi = i * H * 3;
        const vj = j * H * 3;
        const ax = ux[e];
        const ay = uy[e];
        const az = uz[e];
        for (let k = 0; k < H; k++) {
          // PyTorch: left, dsm, right = split(phi * W, H)  → left 在前
          const left = phi[k] * w[k];
          const dsm = phi[H + k] * w[H + k];
          const right = phi[2 * H + k] * w[2 * H + k];
          ds[si + k] += dsm;
          const b3 = vi + k * 3;
          const bj = vj + k * 3;
          dv[b3] += v[bj] * left + right * ax;
          dv[b3 + 1] += v[bj + 1] * left + right * ay;
          dv[b3 + 2] += v[bj + 2] * left + right * az;
        }
      }

      // s = s + Δs ; v = v + Δv
      for (let i = 0; i < n * H; i++) s[i] += ds[i];
      for (let i = 0; i < n * H * 3; i++) v[i] += dv[i];

      // ---- 更新层
      const WU = T[q + 'U.w'];
      const WV = T[q + 'V.w'];
      const WUP = T[q + 'up.w'], BUP = T[q + 'up.b'];
      const W2u = T[q + 'l2.w'], B2u = T[q + 'l2.b'];

      for (let i = 0; i < n; i++) {
        const vi0 = i * H * 3;
        // U[f][c] = Wu[f,:] · v[:,c]；V 同理
        for (let f = 0; f < H; f++) {
          const row = f * H;
          let u0 = 0, u1 = 0, u2 = 0, v0 = 0, v1 = 0, v2 = 0;
          for (let g = 0; g < H; g++) {
            const vg = vi0 + g * 3;
            const vx0 = v[vg], vy0 = v[vg + 1], vz0 = v[vg + 2];
            const wu = WU[row + g];
            const wv = WV[row + g];
            u0 += wu * vx0; u1 += wu * vy0; u2 += wu * vz0;
            v0 += wv * vx0; v1 += wv * vy0; v2 += wv * vz0;
          }
          uVec[f * 3] = u0; uVec[f * 3 + 1] = u1; uVec[f * 3 + 2] = u2;
          vVec[f * 3] = v0; vVec[f * 3 + 1] = v1; vVec[f * 3 + 2] = v2;
          uv[f] = u0 * v0 + u1 * v1 + u2 * v2;
          nv[f] = Math.sqrt(v0 * v0 + v1 * v1 + v2 * v2);
        }

        // s_u = lin2(silu(lin_up([s, |V|])))
        for (let g = 0; g < H; g++) cat[g] = s[i * H + g];
        cat.set(nv, H);
        for (let o = 0; o < H; o++) {
          let acc2 = BUP[o];
          const row = o * 2 * H;
          for (let g = 0; g < 2 * H; g++) acc2 += cat[g] * WUP[row + g];
          updS[o] = silu(acc2);
        }
        for (let o = 0; o < 3 * H; o++) {
          let acc2 = B2u[o];
          const row = o * H;
          for (let g = 0; g < H; g++) acc2 += updS[g] * W2u[row + g];
          mid[o] = acc2;
        }

        for (let f = 0; f < H; f++) {
          dsu[i * H + f] = mid[H + f] * uv[f] + mid[2 * H + f];
          const top = mid[f];
          const b3 = i * H * 3 + f * 3;
          dvu[b3] = v[b3] * top;
          dvu[b3 + 1] = v[b3 + 1] * top;
          dvu[b3 + 2] = v[b3 + 2] * top;
        }
      }

      for (let i = 0; i < n * H; i++) s[i] += dsu[i];
      for (let i = 0; i < n * H * 3; i++) v[i] += dvu[i];

      if (dbg) {
        dbg[`msg${layer}.s`] = Float32Array.from(ds);
        dbg[`msg${layer}.v`] = Float32Array.from(dv);
        dbg[`upd${layer}.s`] = Float32Array.from(dsu);
        dbg[`upd${layer}.v`] = Float32Array.from(dvu);
      }
    }

    // ---- PaiNN 末端两层线性 + SiLU
    const struct = new Float32Array(H);
    const linOut = new Float32Array(H);
    for (let i = 0; i < n; i++) {
      linear(s.subarray(i * H, i * H + H), H, T['lin.w'], H, T['lin.b'], linOut);
      for (let k = 0; k < H; k++) linOut[k] = silu(linOut[k]);
      linear(linOut, H, T['lin.w'], H, T['lin.b'], tmp.subarray(0, H));
      for (let k = 0; k < H; k++) s[i * H + k] = tmp[k];
    }

    // ---- 池化：mean / sum / attention
    const mean = new Float32Array(H);
    const sum = new Float32Array(H);
    const att = new Float32Array(H);
    for (let i = 0; i < n; i++) {
      for (let k = 0; k < H; k++) {
        const val = s[i * H + k];
        mean[k] += val;
        sum[k] += val;
      }
    }
    for (let k = 0; k < H; k++) mean[k] /= n;

    // gate = Linear(tanh(Linear(x)))
    const gateHidden = new Float32Array(H);
    const gateBias = new Float32Array(1);
    const scores = new Float32Array(n);
    let maxScore = -Infinity;
    for (let i = 0; i < n; i++) {
      linear(s.subarray(i * H, i * H + H), H, T['gate0.w'], H, T['gate0.b'], gateHidden);
      for (let k = 0; k < H; k++) gateHidden[k] = Math.tanh(gateHidden[k]);
      linear(gateHidden, H, T['gate2.w'], 1, T['gate2.b'], gateBias);
      scores[i] = gateBias[0];
      if (gateBias[0] > maxScore) maxScore = gateBias[0];
    }
    let denom = 0;
    for (let i = 0; i < n; i++) { scores[i] = Math.exp(scores[i] - maxScore); denom += scores[i]; }
    for (let i = 0; i < n; i++) {
      const alpha = scores[i] / denom;
      for (let k = 0; k < H; k++) att[k] += alpha * s[i * H + k];
    }

    const pooled = new Float32Array(3 * H);
    pooled.set(mean, 0);
    pooled.set(sum, H);
    pooled.set(att, 2 * H);
    linear(pooled, 3 * H, T['pool.w'], H, T['pool.b'], struct);

    if (dbg) {
      dbg.s_final = Float32Array.from(s);
      dbg.mean = mean;
      dbg.sum = sum;
      dbg.att = att;
      dbg.struct = struct;
    }

    // ---- 结构 + 条件 → 融合层 → MLP → 三个头
    const inp = new Float32Array(H + features.length);
    inp.set(struct, 0);
    inp.set(features, H);

    const fus = new Float32Array(meta.model.fusion_dim);
    linear(inp, H + features.length, T['fus.w'], meta.model.fusion_dim, T['fus.b'], fus);
    bnApply(fus, T['fusn.w'], T['fusn.b'], T['fusn.mean'], T['fusn.var'], fus);
    reluInPlace(fus);

    const h1 = new Float32Array(meta.model.mlp[0]);
    linear(fus, meta.model.fusion_dim, T['mlp0.w'], meta.model.mlp[0], T['mlp0.b'], h1);
    bnApply(h1, T['mlp0n.w'], T['mlp0n.b'], T['mlp0n.mean'], T['mlp0n.var'], h1);
    reluInPlace(h1);

    const h2 = new Float32Array(meta.model.mlp[1]);
    linear(h1, meta.model.mlp[0], T['mlp1.w'], meta.model.mlp[1], T['mlp1.b'], h2);
    bnApply(h2, T['mlp1n.w'], T['mlp1n.b'], T['mlp1n.mean'], T['mlp1n.var'], h2);
    reluInPlace(h2);
    if (dbg) {
      dbg.fus = Float32Array.from(fus);
      dbg.h1 = Float32Array.from(h1);
      dbg.h2 = Float32Array.from(h2);
    }

    const out = {};
    const names = ['A', 'Mw', 'Mn'];
    for (let t = 0; t < 3; t++) {
      const hiddenDim = meta.model.head_hidden;
      const head = new Float32Array(hiddenDim);
      const pre = new Float32Array(hiddenDim);
      linear(h2, meta.model.mlp[1], T[`head${t}.w`], hiddenDim, T[`head${t}.b`], head);
      bnApply(head, T[`head${t}n.w`], T[`head${t}n.b`], T[`head${t}n.mean`], T[`head${t}n.var`], pre);
      reluInPlace(pre);
      const single = new Float32Array(1);
      linear(pre, hiddenDim, T[`head${t}.out.w`], 1, T[`head${t}.out.b`], single);
      out[names[t]] = single[0];
    }

    const t1 = (typeof performance !== 'undefined' ? performance : Date).now();
    return {
      lnA: out.A,
      lnMw: out.Mw,
      lnMn: out.Mn,
      A: Math.exp(out.A),
      Mw: Math.exp(out.Mw),
      Mn: Math.exp(out.Mn),
      PDI: Math.exp(out.Mw - out.Mn),
      atoms: n,
      edges: E,
      ms: t1 - t0,
      features: Array.from(features),
    };
  }

  // ---------------------------------------------------------------
  // 分位数 → 百分位
  // ---------------------------------------------------------------
  function percentileOf(grid, values, value) {
    if (!grid || !values) return null;
    if (value <= values[0]) return grid[0];
    if (value >= values[values.length - 1]) return grid[grid.length - 1];
    for (let i = 1; i < values.length; i++) {
      if (value <= values[i]) {
        const t = (value - values[i - 1]) / (values[i] - values[i - 1] || 1);
        return grid[i - 1] + t * (grid[i] - grid[i - 1]);
      }
    }
    return grid[grid.length - 1];
  }

  function percentiles(result, meta) {
    const q = meta.quantiles;
    return {
      A: percentileOf(q.grid, q.lnA, result.lnA),
      Mw: percentileOf(q.grid, q.lnMw, result.lnMw),
      Mn: percentileOf(q.grid, q.lnMn, result.lnMn),
    };
  }

  global.PaiNN = {
    loadModel,
    predict,
    parseXYZ,
    setLocale,
    buildFeatures,
    percentiles,
    formula,
    detectMetal,
    constants: { H, CUTOFF, NRBF, MAX_EMBEDDING, METAL_LABELS, METAL_COLORS, SYMBOLS },
  };
})(typeof window !== 'undefined' ? window : globalThis);
