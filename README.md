# PaiNN Catalyst Performance Predictor

Upload an xTB-optimized catalyst **xyz** structure and run the PaiNN multi-task model locally in the
browser. It returns **catalytic activity A**, **weight-average molecular weight Mw** and
**number-average molecular weight Mn**, plus the PDI derived from the latter two.

Fully static: no backend, no third-party CDN, and structures never leave your machine.
Double-click `index.html` and it works offline.

![Interface preview](docs/preview.png)

---

## Features

- Drag in one or more `.xyz` files; the central metal (Cr / Fe / Co) and the molecular formula are
  detected automatically.
- Chinese / English toggle in the header; the choice is remembered in `localStorage`, and
  `?lang=en` or `?lang=zh` forces a language for a single visit.
- Enter the 14-dimensional conditioning vector (7 numeric fields + metal + cocatalyst + solvent);
  defaults are the training-set medians.
- Results are reported both in log space and in experimental units, annotated with their percentile
  within the training distribution.
- Batch prediction, a result table and CSV export.
- 3D structure preview (drag to rotate, scroll to zoom, double-click to reset).

Inference takes roughly **0.2–0.5 s** per structure on a laptop (110–180 atoms), entirely on the
browser's main thread.

---

## Quick start

**Option 1: open the file directly**

Double-click `index.html` (recent Chrome / Edge / Firefox / Safari all work).
The page issues no network requests; the weights are loaded from `model/model-bundle.js`.

**Option 2: local static server**

```bash
python -m http.server 8000
# open http://127.0.0.1:8000/
```

---

## Input format

Standard xyz:

```
110
Example · Co complex
C    1.234567    2.345678    3.456789
...
Co   0.123456   -0.234567    0.345678
```

- First line is the atom count, second line is a comment, then one `element x y z` line per atom
  (atomic numbers are accepted as well).
- Extended xyz files (ASE / extxyz) are supported; `Lattice=`, `Properties=` and similar fields are
  ignored.
- Single molecule, non-periodic; element atomic numbers must be ≤ 85.
- xTB-optimized geometries are recommended, to match the training data.

---

## Units

| Quantity | Form in the data | Displayed as |
|---|---|---|
| Activity A | `ln A`, with A in g·mmol⁻¹·h⁻¹ | kg·mol⁻¹·h⁻¹ (same numeric value) |
| Mw / Mn | `ln M`, with M in g·mol⁻¹ | kg/mol (numerically equal to kDa) |
| PDI | `exp(ln Mw − ln Mn)` | dimensionless |

---

## Model and performance

| Item | Configuration |
|---|---|
| Encoder | PaiNN, 4 message-passing layers, hidden size 64 |
| Radial basis | Bessel × 20, cutoff 5.0 Å |
| Pooling | mean ⊕ sum ⊕ attention → 64 dims |
| Conditioning | 14 dims (7 numeric + metal atomic number + 2 cocatalyst one-hot + 4 solvent one-hot) |
| Fusion / MLP | 256 → 512 → 512 |
| Heads | 3 × (256 → 1) for ln A, ln Mw and ln Mn |
| Parameters | 1,042,132 |

Test split of the paper (n = 119, log space):

| Target | R² | RMSE | MAE |
|---|---|---|---|
| Activity A | 0.856 | 0.417 | 0.322 |
| Mw | 0.902 | 0.429 | 0.306 |
| Mn | 0.911 | 0.340 | 0.256 |

> Table 2 of the paper reports R² = 0.860 / 0.919 / 0.905; the values above are recomputed on the
> test split for the exact weights shipped with this site.

---

## Numerical fidelity

The browser engine (`assets/engine.js`) mirrors the PyTorch forward pass layer by layer: message
passing, update blocks, pooling, BatchNorm and the three prediction heads.
`tools/test_parity.js` compares both implementations on 6 test structures; the maximum prediction
deviation is **2.9×10⁻⁶** in log units, and intermediate tensors agree to within 5×10⁻⁶.

One implementation detail is worth calling out. The training pipeline builds the distance matrix with
`torch.cdist` and removes self-loops via `distances > 0`. In float32, cdist takes the expanded form
‖a‖² + ‖b‖² − 2a·b, which leaves a spurious residual of roughly 10⁻³ on the diagonal, so about 9% of
atoms keep a self-loop. The model was trained on such graphs, and the engine reproduces that residual
using the same float32 operation order — without it, the test-set R² drops from 0.856 to 0.67.

---

## Repository layout

```
index.html                 page markup
assets/style.css           styles
assets/i18n.js             UI strings (Chinese / English)
assets/engine.js           PaiNN inference engine (xyz parsing + forward pass)
assets/viewer.js           Canvas 3D structure preview
assets/app.js              UI logic (upload, conditions, results, CSV)
model/model-bundle.js      weights (base64 float32) + model metadata, generated
model/model-card.json      the same metadata, for reading
examples/                  example structures and the built-in examples script
tools/export_model.py      export model-bundle.js from a PyTorch checkpoint
tools/make_reference.py    generate the parity reference data
tools/test_parity.js       numerical parity check against PyTorch
tools/e2e.js               end-to-end interaction test (Edge + CDP)
tools/shot.js              full-page screenshot utility (Edge + CDP)
```

---

## Regenerating the weights

The deployed weights come from the paper's checkpoint
`SI/script2/04_shap_analyze_nn/best_model_3task_painn.pt`. To swap in another model:

```bash
D:\Anaconda\envs\MLweb\python.exe tools/export_model.py --ckpt <path/to/new.pt>
node tools/test_parity.js     # optional: re-check after updating the reference data
```

`export_model.py` assumes this project sits next to the paper workspace (`SI/` at the same level).
If the directory layout differs, edit `WORKSPACE` at the top of the script or pass `--ckpt`.
The exporter needs `torch`, `numpy` and `torch_geometric` (the latter only to recompute the test
metrics).

---

## Development scripts

```bash
# 1) local server (required by the E2E test)
python -m http.server 8765

# 2) numerical parity
node tools/test_parity.js

# 3) interaction test (requires Edge)
node tools/e2e.js

# 4) full-page screenshot
node tools/shot.js 1440 900 tools/preview.png
```

---

## Known limitations

- **Applicability domain**: the model was trained on literature data for ethylene polymerization
  with PDI-type Fe / Co / Cr catalysts (1,493 records from 58 sources). Structures or conditions far
  outside that distribution should be treated as trend estimates only.
- **Conditions must be supplied**: the same catalyst behaves very differently across temperature,
  pressure and Al/metal ratio, so an xyz file alone cannot determine the outcome. The page defaults
  to training-set medians.
- **Geometry units**: coordinates must be in Å and describe the same kind of species as the training
  data (neutral, single molecule).
- **Browser support**: modern Chrome / Edge / Firefox / Safari. The page relies on no WebAssembly,
  WebGL, third-party CDN or service worker.

---

## Citation

If this page or the model is useful in your research, please cite the corresponding paper
(DOI / journal information to be added).

## License

The page code may be used freely for academic and research purposes. The model weights and training
data remain copyright of the paper authors.
