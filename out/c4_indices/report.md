# C4 任务A 运行报告：把"计数级支持"升级为"索引级可复现"（out/c4_indices）

- 生成时间：2026-11-11；执行者：AutoClaw（本机）
- 环境：python 3.11.17 / sklearn 1.9.1 / numpy 2.4.6 / pandas 3.0.6 / joblib 1.6.0；n_jobs=1；未联网；未碰板卡
- 性质：管线与 `a1_intact.py` / `a2_ptq.py` / `a4_transfer.py` 逐行同源，**口径零改动**，只增加落盘。

## 做了什么

| 子任务 | 脚本 | 新增落盘 |
|---|---|---|
| A1 intact 级联 | `c4_a1_indices.py` | `a1_buckets.npz`（逐 capture 测试半区：bucket_index/y_any/y_maj/gate/pred_cascade/pred_rf_only）、`a1_model.joblib`、`a1_manifest.json`（sel 4,403 行号、逐 capture cut_t/cut_b、nom/pmt 规范化 SHA256、模型 SHA256、阈值、验收） |
| A2 PTQ | `c4_a2_manifest.py` | `a2_manifest.json`（state_dict SHA256 `1c7360e0…`、四个 npy 的 SHA256、三阈值、cal_A=va 前 4000 窗、**cal_B 4,000 个帧索引逐位重算**（idxs_tr=82,396、step=10）、验收复核） |
| A4 迁移 | `c4_a4_indices.py` | `a4_cal_test_scores.npz`（CH/OT 标定与测试段逐桶分数+标签，源/目标模型各一套）、`rf_ch.joblib`/`rf_ot.joblib`、`a4_manifest.json`（四阈值、先验哈希、8 行结果与 a4_transfer.json 对照） |

## 验收（全部 PASS，逐项）

| 项 | 期望 | 实测 | 结果 |
|---|---|---|---|
| A1 cascade pooled tp/fp/fn/tn | 3205 / 0 / 19 / 3253 | 3205 / 0 / 19 / 3253 | PASS ✅ |
| A1 gate-only pooled tp/fp/fn/tn | 3219 / 0 / 5 / 3253 | 3219 / 0 / 5 / 3253 | PASS ✅ |
| A1 majority 正类桶 | 546 | 546（dos 514 + fuzzy 32 + gear 0 + rpm 0） | PASS ✅ |
| A2 float F1 / FPR | 0.9974 / 4.879e-05 | 0.9974 / 4.879e-05 | PASS ✅ |
| A2 INT8 重标（val）F1 | 0.9975 | 0.997536（int8B_recal 0.997454 → 同为 0.9975） | PASS ✅ |
| A4 CH→OT target | thr 0.6274、F1 0.779468、205/0/116/260 | 0.6274 / 0.779468 / 205/0/116/260 | PASS ✅ |

A4 另做八行全对照：`CH->CH|source/target`、`OT->OT|*`、`CH->OT|*`、`OT->CH|*` 与 `out/a4/a4_transfer.json` **逐行 EXACT**（threshold/F1/P/R/FPR/tp/fp/fn/tn 全等）。
A2 逐窗分数未重算（`out/a2/*.npy` 已有），本 manifest 绑定其哈希；cal_B 索引按 a2 的 rng 消耗序逐位重算。

## 与验收值偏差

无。异常：无（开发期修复三处脚本笔误——路径层级、log 签名、一处多余右括号——修复后全量重跑，最终结果以上表为准）。

## 交付文件（本目录）与 sha256

| 文件 | 大小(B) | sha256 |
|---|---:|---|
| a1_buckets.npz | 16,028 | `8167bf758b4d9fd53f1a25d21f700277b2a83827876c37dda5a30c3929e6b14d` |
| a1_manifest.json | 41,208 | `00de60b784c2a20d5fd202f6da1204986e9ba9ef62918b30b6ece7b06554005a` |
| a1_model.joblib | 2,679,721 | `0a1b0837cd1d88c6832221327c2c6e39721c3670dbf7d1f15af6e0e9455cb889` |
| a2_manifest.json | 52,321 | `e87d553d3495372841dabbba85b5e60123cfb2060e739e08936a40dd62479f75` |
| a4_cal_test_scores.npz | 5,456 | `03aa537b2730e25a6d1d6e3c6e126db747e9dba58f85fdb74e06597492eb5c76` |
| a4_manifest.json | 3,822 | `9768b18e2a81bcf63048f3bf58e37dc07bab63fea6248f1ae627602f01a73a31` |
| rf_ch.joblib | 192,521 | `d9788d5aca2fbf0dce85ecf3d050807bd75fd160a3e3519b0957e50c6f5655dc` |
| rf_ot.joblib | 220,521 | `9d1eadb9559512985c23d79a3d8ad67680a2f3200f5a2177e596f67cbff2c973` |
| c4_a1_indices.py | 12,254 | `13c59df8593a2a8ce84cfd15f2d3331e6565ea69a8236d3f679aa586266be446` |
| c4_a2_manifest.py | 8,023 | `2c3a08a79bee95cda72b7dd7e656ff715bb0526564a26b0a3791f7b37b57b639` |
| c4_a4_indices.py | 15,135 | `3d301a67c47322990e8d1f80a02b7e5fd39e1b0bece5ce2a10e2a2f740174eb5` |

镜像副本：`v5_supp_20261109\out\c4_indices`（任务单 §输出；由运行方复制，逐字节一致）。

## 复跑命令

```powershell
$py = "E:\SCI\miniconda3\envs\canids\python.exe"
& $py "...\门控曲线与per-capture区间_GML\out\c4_indices\c4_a1_indices.py"    # A1（~25s）
& $py "...\门控曲线与per-capture区间_GML\out\c4_indices\c4_a2_manifest.py"    # A2（~1s）
& $py "...\门控曲线与per-capture区间_GML\out\c4_indices\c4_a4_indices.py"    # A4（~7s）
```

## 备注（对应 A22/A23 的回应口径）

至此 A22/A23 所列四件齐备：**saved scores**（a4_cal_test_scores.npz、out/a2/*.npy 哈希绑定）、
**bucket indices**（a1_buckets.npz 的 bucket_index + cal_B 索引）、**training sel**（a1_manifest.training_sel，
4,403 行可复算）、**model identity**（a1_model.joblib / rf_ch / rf_ot joblib + state_dict SHA256 + 先验
nom/pmt 规范化 SHA256）。"计数对应"升级为"索引级可复现"：第三方可用这些文件+同环境重建逐桶判定。
