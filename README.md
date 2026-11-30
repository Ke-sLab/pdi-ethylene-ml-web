# PaiNN 聚合催化剂性能预测 · 浏览器端

上传 xTB 优化的催化剂 **xyz** 结构，在浏览器里本地跑 PaiNN 多任务模型，同时得到
**催化活性 A**、**重均分子量 Mw**、**数均分子量 Mn**（以及由二者导出的 PDI）。

纯静态页面：没有后端、没有第三方 CDN、结构文件不会离开本机，可以直接托管在 GitHub Pages，
也可以双击 `index.html` 离线使用。

![界面预览](docs/preview.png)

---

## 能做什么

- 拖入一个或多个 `.xyz` 文件，自动识别中心金属（Cr / Fe / Co）与化学式；
- 按真实实验条件填写 14 维条件向量（7 个数值 + 金属 + 助催化剂 + 溶剂），默认取训练集中位数；
- 结果同时给出对数值与实验单位，并标注该预测在训练集分布中的分位；
- 批量预测、结果表格与 CSV 导出；
- 三维结构预览（拖动旋转、滚轮缩放、双击复位）。

单结构推理在普通笔记本上约 **0.2–0.5 秒**（110–180 原子），全部在浏览器主线程完成。

---

## 快速开始

**方式一：直接打开**

双击 `index.html` 即可（Chrome / Edge / Firefox / Safari 新版本均可）。
页面不发起任何网络请求，模型权重随 `model/model-bundle.js` 一起加载。

**方式二：本地静态服务器**

```bash
python -m http.server 8000
# 打开 http://127.0.0.1:8000/
```

---

## 部署到 GitHub Pages

1. 新建一个仓库，把本目录（`painn-web/`）里的**全部文件**推到仓库根目录；
2. 打开仓库 **Settings → Pages**：
   - 推荐：**Source = GitHub Actions**（仓库已含 `.github/workflows/pages.yml`，推送后自动部署）；
   - 或者：**Source = Deploy from a branch**，选择 `main` 分支的 `/ (root)`；
3. 等一两分钟，访问 `https://<用户名>.github.io/<仓库名>/`。

所有资源都用相对路径，因此不管部署在域名根目录还是 `/<repo>/` 子路径下都不用改配置。
仓库体积主要来自 `model/model-bundle.js`（约 5.3 MB，其中权重 4 MB），远低于 GitHub 限制。

> 如果改用 Actions 部署，请把 Pages 的 Source 也设为 "GitHub Actions"，否则工作流不会发布站点。

---

## 输入格式

标准 xyz：

```
110
示例 · Co 配合物
C    1.234567    2.345678    3.456789
...
Co   0.123456   -0.234567    0.345678
```

- 第一行原子数，第二行注释，之后每行 `元素 x y z`（也接受原子序数）；
- 扩展 xyz（ASE / extxyz）同样可读，`Lattice=`、`Properties=` 等字段会被忽略；
- 仅支持单分子、非周期结构；元素原子序数需 ≤ 85；
- 建议使用 xTB 优化后的几何，与训练数据的处理方式保持一致。

---

## 单位约定

| 量 | 数据中的形式 | 页面显示 |
|---|---|---|
| 活性 A | `ln A`，A 为 g·mmol⁻¹·h⁻¹ | kg·mol⁻¹·h⁻¹（数值相等） |
| Mw / Mn | `ln M`，M 为 g·mol⁻¹ | kg/mol（数值上等于 kDa） |
| PDI | `exp(ln Mw − ln Mn)` | 无量纲 |

---

## 模型与性能

| 项目 | 配置 |
|---|---|
| 编码器 | PaiNN，4 层消息传递，隐藏维度 64 |
| 径向基 | Bessel × 20，截断半径 5.0 Å |
| 池化 | mean ⊕ sum ⊕ attention → 64 维 |
| 条件向量 | 14 维（7 数值 + 金属原子序数 + 2 助催化剂 one-hot + 4 溶剂 one-hot） |
| 融合 / MLP | 256 → 512 → 512 |
| 输出头 | 3 ×（256 → 1），分别对应 ln A、ln Mw、ln Mn |
| 参数量 | 1,042,132 |

测试集（论文划分，n = 119，对数空间）：

| 目标 | R² | RMSE | MAE |
|---|---|---|---|
| 活性 A | 0.856 | 0.417 | 0.322 |
| Mw | 0.902 | 0.429 | 0.306 |
| Mn | 0.911 | 0.340 | 0.256 |

> 论文表 2 报告值为 R² = 0.860 / 0.919 / 0.905；上表是随站点发布的同一权重在测试集上的复算值。

---

## 数值一致性

浏览器端 `assets/engine.js` 是对 PyTorch 前向的逐层复刻（消息传递、更新、池化、BatchNorm、三个预测头）。
`tools/test_parity.js` 用 6 个测试结构对拍，最大预测偏差 **2.9×10⁻⁶**（对数单位），中间张量偏差 ≤ 5×10⁻⁶。

有一个值得说明的实现细节：训练管线用 `torch.cdist` 生成距离矩阵并以 `distances > 0` 去掉自环，
而 float32 的 cdist 走 `‖a‖² + ‖b‖² − 2a·b` 路径，对角线会残留约 10⁻³ 的伪距离，
使大约 9% 的原子被当作自环保留下来。模型是在这种图上训练的，
所以引擎按同样的 float32 运算顺序复现了这个残差，否则测试集 R² 会从 0.856 掉到 0.67。

---

## 目录结构

```
index.html                 页面骨架
assets/style.css           样式
assets/engine.js           PaiNN 推理引擎（xyz 解析 + 前向）
assets/viewer.js           Canvas 三维结构预览
assets/app.js              交互逻辑（上传、条件、结果、CSV）
model/model-bundle.js      权重（base64 float32）+ 模型元数据，自动生成
model/model-card.json      同上元数据，便于阅读
examples/                  示例结构与内置示例脚本
tools/export_model.py      从 PyTorch 检查点导出 model-bundle.js
tools/make_reference.py    生成对拍参考数据
tools/test_parity.js       引擎与 PyTorch 的数值对拍
tools/e2e.js               端到端交互测试（Edge + CDP）
tools/shot.js              整页截图工具（Edge + CDP）
```

---

## 重新生成权重

站点里的权重来自论文配套检查点 `SI/script2/04_shap_analyze_nn/best_model_3task_painn.pt`。
若要替换模型：

```bash
D:\Anaconda\envs\MLweb\python.exe tools/export_model.py --ckpt <新的 .pt 路径>
node tools/test_parity.js     # 可选：更新参考数据后对拍
```

`export_model.py` 默认按本项目位于论文工作目录（`SI/` 的同一级）来定位数据；
如果目录结构不同，请修改脚本顶部的 `WORKSPACE` 或传入 `--ckpt`。
导出脚本依赖 `torch`、`numpy`、`torch_geometric`（仅用于复算测试集指标）。

---

## 开发脚本

```bash
# 1) 启动本地服务（E2E 需要）
python -m http.server 8765

# 2) 数值对拍
node tools/test_parity.js

# 3) 交互测试（需要本机 Edge）
node tools/e2e.js

# 4) 整页截图
node tools/shot.js 1440 900 tools/preview.png
```

---

## 已知限制

- **适用域**：模型训练于 PDI 型 Fe / Co / Cr 催化剂乙烯聚合文献数据（1493 条记录、58 篇来源）。
  结构或条件远离训练分布时，预测只能作为趋势参考。
- **条件必须由用户提供**：同一结构在不同温度、压力、Al/金属比下性能差异很大，
  仅凭 xyz 无法唯一确定结果；页面默认使用训练集中位数。
- **结构尺度**：坐标必须以 Å 为单位，且与训练数据同一分子（中性、单分子）。
- **浏览器兼容性**：现代 Chrome / Edge / Firefox / Safari 均可；页面不依赖 WebAssembly、WebGL、
  第三方 CDN 或 Service Worker。

---

## 引用

若本页面或模型对你的研究有帮助，请引用对应论文（待补充 DOI / 期刊信息）。

## 许可

页面代码可自由用于学术与研究用途；模型权重与训练数据版权归论文作者所有。
