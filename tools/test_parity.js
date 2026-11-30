/* 浏览器引擎与 PyTorch 的数值对拍。
 * 运行: node tools/test_parity.js
 */
'use strict';

const fs = require('fs');
const path = require('path');

global.window = globalThis;
require(path.join(__dirname, '..', 'model', 'model-bundle.js'));
require(path.join(__dirname, '..', 'assets', 'engine.js'));

const PaiNN = globalThis.PaiNN;
const bundle = globalThis.MODEL_BUNDLE;
const ref = JSON.parse(fs.readFileSync(path.join(__dirname, 'reference.json'), 'utf8'));

const model = PaiNN.loadModel(bundle);
console.log(`模型参数: ${model.params.toLocaleString()}  meta.arch=${model.meta.model.arch}`);

let worst = 0;
let failed = 0;
for (const c of ref.cases) {
  const atoms = c.atoms.map((a) => ({ symbol: a.symbol, z: a.znum, x: a.x, y: a.y, zc: a.z }));
  const cond = Object.assign({}, c.conditions, {
    metal: c.metal,
    co_catalyst: c.co_catalyst,
    solvent: c.solvent,
  });

  // 1) 条件编码必须与训练集 features 一致
  const feats = Array.from(PaiNN.buildFeatures(model.meta, cond));
  let featDiff = 0;
  for (let i = 0; i < feats.length; i++) {
    featDiff = Math.max(featDiff, Math.abs(feats[i] - c.features[i]));
  }

  // 2) 预测对拍
  const res = PaiNN.predict(model, atoms, cond);
  const diff = Math.max(
    Math.abs(res.lnA - c.expected.lnA),
    Math.abs(res.lnMw - c.expected.lnMw),
    Math.abs(res.lnMn - c.expected.lnMn),
  );
  worst = Math.max(worst, diff);

  const ok = diff < 2e-4 && featDiff < 1e-5;
  if (!ok) failed++;
  console.log(
    `${ok ? 'PASS' : 'FAIL'}  ${c.id.padEnd(38)} n=${String(atoms.length).padStart(3)} ` +
    `E=${String(res.edges).padStart(5)}  Δfeat=${featDiff.toExponential(1)}  ` +
    `Δpred=${diff.toExponential(2)}  [lnA ${res.lnA.toFixed(4)} vs ${c.expected.lnA.toFixed(4)}]  ${res.ms.toFixed(0)} ms`,
  );
}

console.log(`\n最大预测偏差: ${worst.toExponential(2)}`);
if (failed) {
  console.error(`${failed} 个样本未通过`);
  process.exit(1);
}
console.log('全部通过');
