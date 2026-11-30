# -*- coding: utf-8 -*-
"""生成浏览器引擎的对拍参考数据。

从论文测试集中挑选若干结构，用 PyTorch 原模型算出参考预测值，
连同原子坐标、原始反应条件一并写入 tools/reference.json。

运行:
  D:\\Anaconda\\envs\\MLweb\\python.exe tools\\make_reference.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
WORKSPACE = ROOT.parent
SPLITS = WORKSPACE / "SI" / "script2" / "01_data_preprocessing" / "dataset_split_3task_log"

sys.path.insert(0, str(WORKSPACE / "SI" / "script2" / "03_GNN_baye_train"))
sys.path.insert(0, str(WORKSPACE / "SI" / "script2" / "03_GNN_baye_train" / "painn"))

from schnet2_gred_v2 import JointTrainingModel  # noqa: E402
from torch_geometric.data import Batch  # noqa: E402

CONFIG = dict(
    gnn_type="painn", schnet_hidden=64, fc_input_dim=14,
    mlp_hidden_dims=[512, 512], fusion_dim=256, num_tasks=3,
    task_types=["regression"] * 3, head_hidden=256,
    dropout=0.06746473129851475, num_interactions=4, cutoff=5.0,
)

NUMERIC_KEYS = ["temperature", "pressure", "reaction_time", "catalyst_amount_mmol",
                "Al_to_metal_ratio", "solvent_volume_ml", "solvent_molar_mass"]

SYMBOLS = ('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr '
           'Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu '
           'Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg '
           'Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split()


def main() -> int:
    ckpt = WORKSPACE / "SI" / "script2" / "04_shap_analyze_nn" / "best_model_3task_painn.pt"
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = sd.get("model_state_dict", sd)
    model = JointTrainingModel(**CONFIG)
    model.load_state_dict(sd)
    model.eval()

    ds = torch.load(SPLITS / "test_dataset_3task.pt", weights_only=False)
    batch = Batch.from_data_list(ds)
    with torch.no_grad():
        pred, _, _, _ = model(batch.z, batch.pos, batch.batch, batch.features, task_id=0, return_all=True)
    pred = pred.numpy()

    # 选不同金属、不同原子数的样本
    picks, seen = [], set()
    order = sorted(range(len(ds)), key=lambda i: (-int(ds[i].features[0, 7]), -len(ds[i].z)))
    for i in order:
        metal = int(ds[i].features[0, 7])
        key = (metal, int(len(ds[i].z)) > 110)
        if key in seen:
            continue
        seen.add(key)
        picks.append(i)
    picks = sorted(picks)[:6]

    cases = []
    for i in picks:
        d = ds[i]
        raw = d.numeric_features_raw.tolist()
        co = int(torch.argmax(d.co_catalyst_onehot[0]))
        solv = int(torch.argmax(d.solvent_onehot[0]))
        cases.append({
            "id": str(d.name),
            "metal": int(d.features[0, 7]),
            "conditions": dict(zip(NUMERIC_KEYS, raw)),
            "co_catalyst": co,
            "solvent": solv,
            "features": d.features[0].tolist(),
            "atoms": [{"symbol": SYMBOLS[int(z) - 1], "znum": int(z),
                       "x": float(p[0]), "y": float(p[1]), "z": float(p[2])}
                      for z, p in zip(d.z, d.pos)],
            "expected": {"lnA": float(pred[i, 0]), "lnMw": float(pred[i, 1]), "lnMn": float(pred[i, 2])},
        })

    out = {"model": {"checkpoint": ckpt.name, "config": CONFIG}, "cases": cases}
    path = ROOT / "tools" / "reference.json"
    path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print(f"写入 {path}，共 {len(cases)} 个样本")
    for c in cases:
        print(f"  {c['id']:40s} Z={c['metal']} n={len(c['atoms']):3d} lnA={c['expected']['lnA']:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
