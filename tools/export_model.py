# -*- coding: utf-8 -*-
"""把训练好的 PaiNN 检查点导出为浏览器可直接加载的静态资源。

产物:
  model/model-bundle.js   权重(base64 float32) + 元数据，单个 <script> 即可加载
  model/model-card.json   同样的元数据（便于阅读/二次开发）

运行（在项目根目录）:
  D:\\Anaconda\\envs\\MLweb\\python.exe tools\\export_model.py

依赖: torch, numpy, torch_geometric（仅用于复算测试集指标，缺失时自动跳过）。
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent          # painn-web/
WORKSPACE = ROOT.parent                                 # 论文工作目录（内含 SI/）
DEFAULT_CKPT = WORKSPACE / "SI" / "script2" / "04_shap_analyze_nn" / "best_model_3task_painn.pt"
SPLITS = WORKSPACE / "SI" / "script2" / "01_data_preprocessing" / "dataset_split_3task_log"

# 与训练时一致的模型配置（03_GNN_baye_train 的贝叶斯优化结果）
MODEL_CONFIG = dict(
    gnn_type="painn",
    schnet_hidden=64,
    fc_input_dim=14,
    mlp_hidden_dims=[512, 512],
    fusion_dim=256,
    num_tasks=3,
    head_hidden=256,
    dropout=0.06746473129851475,
    num_interactions=4,
    cutoff=5.0,
)

NUMERIC_FEATURES = [
    # key, label, unit, 说明
    ("temperature", "温度", "°C", "聚合反应温度"),
    ("pressure", "乙烯压力", "bar", "单体分压 / 总压"),
    ("reaction_time", "反应时间", "h", "聚合时长"),
    ("catalyst_amount_mmol", "催化剂用量", "mmol", "中心金属配合物投料量"),
    ("Al_to_metal_ratio", "Al/金属比", "mol/mol", "助催化剂与中心金属的摩尔比"),
    ("solvent_volume_ml", "溶剂体积", "mL", "聚合溶剂体积"),
    ("solvent_molar_mass", "溶剂摩尔质量", "g/mol", "溶剂（或混合溶剂）摩尔质量"),
]

METAL_LABELS = {24: "Cr", 26: "Fe", 27: "Co"}
CO_LABELS = ["MAO", "MMAO"]
SOLVENT_LABELS = ["heptane", "n-hexane", "toluene", "toluene/CH2Cl2"]
SOLVENT_MOLAR_MASS = [100.2, 86.18, 92.14, 92.14]


def short_name(key: str) -> str:
    """把 PyTorch state_dict 的键压缩成引擎里用的短名。"""
    k = key
    pre = "feature_extractor.struct_extractor.backend."
    if k == pre + "embedding.weight":
        return "emb"
    if k.startswith(pre + "painn."):
        rest = k[len(pre + "painn."):]
        if rest in ("lin.weight", "lin.bias"):
            return "lin." + rest.split(".")[-1][0]  # lin.w / lin.b
        if rest.startswith("list_message."):
            _, idx, name = rest.split(".", 2)
            tail = name.split(".")
            if name == "RBF.freqs":
                return f"msg{idx}.freqs"
            layer = {"lin1": "l1", "lin2": "l2", "lin_rbf": "rbf"}[tail[0]]
            return f"msg{idx}.{layer}.{tail[1][0]}"
        if rest.startswith("list_update."):
            _, idx, name = rest.split(".", 2)
            tail = name.split(".")
            if tail[0] == "lin_up":
                return f"upd{idx}.up.{tail[1][0]}"
            if tail[0] == "denseU":
                return f"upd{idx}.U.w"
            if tail[0] == "denseV":
                return f"upd{idx}.V.w"
            if tail[0] == "lin2":
                return f"upd{idx}.l2.{tail[1][0]}"
        raise KeyError(f"未映射的 PaiNN 参数: {key}")
    if k.startswith("feature_extractor.struct_extractor.attention.gate_nn."):
        rest = k[len("feature_extractor.struct_extractor.attention.gate_nn."):]
        idx, kind = rest.split(".")
        return f"gate{idx}.{kind[0]}"
    if k.startswith("feature_extractor.struct_extractor.output_layer."):
        return "pool." + k.rsplit(".", 1)[-1][0]
    if k.startswith("feature_extractor.fusion_layer."):
        rest = k[len("feature_extractor.fusion_layer."):]
        idx, kind = rest.split(".")
        if idx == "0":
            return "fus." + kind[0]
        return "fusn." + {"weight": "w", "bias": "b", "running_mean": "mean", "running_var": "var"}[kind]
    if k.startswith("feature_extractor.mlp."):
        rest = k[len("feature_extractor.mlp."):]
        idx, kind = rest.split(".")
        group = {"0": "mlp0", "1": "mlp0n", "4": "mlp1", "5": "mlp1n"}[idx]
        suffix = {"weight": "w", "bias": "b", "running_mean": "mean", "running_var": "var"}[kind]
        return f"{group}.{suffix}"
    if k.startswith("prediction_heads."):
        rest = k[len("prediction_heads."):]
        task, idx, kind = rest.split(".")
        group = {"0": f"head{task}", "1": f"head{task}n", "4": f"head{task}.out"}[idx]
        suffix = {"weight": "w", "bias": "b", "running_mean": "mean", "running_var": "var"}[kind]
        return f"{group}.{suffix}"
    raise KeyError(f"未映射的参数: {key}")


def build_weight_payload(state_dict: dict) -> tuple[str, list]:
    tensors, chunks = [], []
    offset = 0
    for name, value in state_dict.items():
        if not torch.is_tensor(value):
            continue
        if name.endswith("num_batches_tracked"):
            continue
        arr = value.detach().cpu().to(torch.float32).numpy()
        flat = np.ascontiguousarray(arr.reshape(-1))
        chunks.append(flat.astype("<f4").tobytes())
        tensors.append({"name": short_name(name), "shape": list(arr.shape), "offset": offset, "size": int(arr.size)})
        offset += int(arr.size)
    blob = b"".join(chunks)
    b64 = base64.b64encode(blob).decode("ascii")
    return b64, tensors


def dataset_quantiles(ds, n_points: int = 201):
    """训练集目标分位数，用于网页上的“相对训练集位置”条。"""
    y = torch.stack([torch.cat([d.y, d.y_2, d.y_4]) for d in ds])  # [N,3]
    qs = np.linspace(0, 100, n_points)
    out = {}
    names = ["lnA", "lnMw", "lnMn"]
    for i, name in enumerate(names):
        vals = y[:, i].numpy()
        out[name] = [float(np.percentile(vals, q)) for q in qs]
    out["grid"] = [float(q) for q in qs]
    return out


def evaluate_metrics():
    """在原测试集上复算 R² / RMSE / MAE（尽力而为）。"""
    try:
        base = str(WORKSPACE / "SI" / "script2" / "03_GNN_baye_train")
        sys.path.insert(0, base)
        sys.path.insert(0, base + "/painn")
        from schnet2_gred_v2 import JointTrainingModel  # noqa: WPS433
        from torch_geometric.data import Batch  # noqa: WPS433
    except Exception as exc:  # pragma: no cover - 环境缺失时降级
        print(f"[warn] 跳过指标复算: {exc}")
        return None

    sd = torch.load(DEFAULT_CKPT, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    model = JointTrainingModel(**MODEL_CONFIG)
    model.load_state_dict(sd)
    model.eval()

    ds = torch.load(SPLITS / "test_dataset_3task.pt", weights_only=False)
    batch = Batch.from_data_list(ds)
    with torch.no_grad():
        pred, _, _, _ = model(batch.z, batch.pos, batch.batch, batch.features, task_id=0, return_all=True)
    pred = pred.numpy()
    true = torch.stack([batch.y, batch.y_2, batch.y_4], dim=1).numpy()

    metrics = {}
    for i, name in enumerate(("A", "Mw", "Mn")):
        p, t = pred[:, i], true[:, i]
        ss_res = float(((p - t) ** 2).sum())
        ss_tot = float(((t - t.mean()) ** 2).sum())
        metrics[name] = {
            "r2": 1.0 - ss_res / ss_tot,
            "rmse": float(np.sqrt(((p - t) ** 2).mean())),
            "mae": float(np.abs(p - t).mean()),
            "n": int(len(p)),
        }
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--out", type=Path, default=ROOT / "model")
    args = parser.parse_args()

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)
    print(f"检查点: {args.ckpt}")
    print(f"参数张量: {len(state_dict)}")

    b64, tensors = build_weight_payload(state_dict)
    n_params = sum(t["size"] for t in tensors)
    print(f"参数总数: {n_params:,}  权重体积: {len(b64) * 3 / 4 / 1024 / 1024:.2f} MB (base64)")

    train = torch.load(SPLITS / "train_dataset_3task.pt", weights_only=False)
    val = torch.load(SPLITS / "val_dataset_3task.pt", weights_only=False)
    test = torch.load(SPLITS / "test_dataset_3task.pt", weights_only=False)
    all_ds = train + val + test
    raw = torch.stack([d.numeric_features_raw for d in all_ds])
    natoms = [int(d.z.shape[0]) for d in all_ds]

    numeric_meta = []
    for i, (key, label, unit, desc) in enumerate(NUMERIC_FEATURES):
        col = raw[:, i]
        numeric_meta.append({
            "key": key,
            "label": label,
            "unit": unit,
            "desc": desc,
            "min": float(col.min()),
            "max": float(col.max()),
            "median": float(col.median()),
            "default": round(float(col.median()), 4),
        })
    # 默认值取训练集中位数（与训练分布一致，避免一开始就外推）
    for item in numeric_meta:
        item["default"] = round(float(item["median"]), 4)

    metrics = evaluate_metrics()

    meta = {
        "schema": 1,
        "generated_at": date.today().isoformat(),
        "model": {
            "name": "PaiNN-MT3",
            "display": "PaiNN 多任务催化剂性能模型",
            "arch": "PaiNN",
            "num_layers": MODEL_CONFIG["num_interactions"],
            "hidden": MODEL_CONFIG["schnet_hidden"],
            "cutoff": MODEL_CONFIG["cutoff"],
            "n_rbf": 20,
            "num_embeddings": 86,
            "params": int(n_params),
            "fusion_dim": MODEL_CONFIG["fusion_dim"],
            "mlp": MODEL_CONFIG["mlp_hidden_dims"],
            "head_hidden": MODEL_CONFIG["head_hidden"],
            "pooling": "mean ⊕ sum ⊕ attention",
            "checkpoint": args.ckpt.name,
            "sha256": hashlib.sha256(open(args.ckpt, "rb").read()).hexdigest()[:16],
        },
        "conditions": {
            "numeric": numeric_meta,
            "metal": {
                "labels": METAL_LABELS,
                "note": "以原子序数直接输入（Cr=24, Fe=26, Co=27）",
            },
            "co_catalyst": {"labels": CO_LABELS},
            "solvent": {"labels": SOLVENT_LABELS, "molar_mass": SOLVENT_MOLAR_MASS},
            "defaults": {
                "metal": 26,
                "co_catalyst": 0,
                "solvent": 2,
            },
        },
        "targets": {
            "A": {"label": "催化活性", "symbol": "A", "unit": "kg·mol⁻¹·h⁻¹", "space": "ln", "desc": "产量 / (催化剂 mmol × 时间 h)"},
            "Mw": {"label": "重均分子量", "symbol": "Mw", "unit": "kg/mol", "space": "ln", "desc": "指数还原后除以 1000"},
            "Mn": {"label": "数均分子量", "symbol": "Mn", "unit": "kg/mol", "space": "ln", "desc": "指数还原后除以 1000"},
        },
        "metrics": metrics,
        "quantiles": dataset_quantiles(train),
        "dataset": {
            "records": len(all_ds),
            "train": len(train),
            "val": len(val),
            "test": len(test),
            "atoms_min": min(natoms),
            "atoms_max": max(natoms),
            "sources": 58,
        },
    }

    args.out.mkdir(parents=True, exist_ok=True)
    bundle = {"meta": meta, "tensors": tensors, "weights": b64}
    payload = json.dumps(bundle, ensure_ascii=False, separators=(",", ":"))
    js = (
        "/* 由 tools/export_model.py 自动生成，请勿手动修改。\n"
        " * 权重为 float32 小端序 base64；tensors 中 offset/size 以元素为单位。 */\n"
        "window.MODEL_BUNDLE=" + payload + ";\n"
    )
    (args.out / "model-bundle.js").write_text(js, encoding="utf-8")
    (args.out / "model-card.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已写入: {args.out / 'model-bundle.js'}  ({(args.out / 'model-bundle.js').stat().st_size / 1024 / 1024:.2f} MB)")
    if metrics:
        for k, v in metrics.items():
            print(f"  test {k}: R²={v['r2']:.4f} RMSE={v['rmse']:.4f} MAE={v['mae']:.4f} n={v['n']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
