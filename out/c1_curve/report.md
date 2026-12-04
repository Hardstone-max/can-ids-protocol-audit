# C1 运行报告：门控 operating curve + per-capture 区间

- 生成时间：2026-11-11T16:12:24；总耗时 20.7s；峰值内存：实测 2267 MiB
- 环境：python 3.11.17 / sklearn 1.9.1 / numpy 2.4.6 / pandas 3.0.6；n_jobs=1（沙箱禁命名管道）；未联网
- 脚本：`c1_curve.py`（sha256 前 16 位 `66b55fa6fc3ced86`，全文见 curve.json.script.sha256）

## 1. q 列表与桶数

- q ∈ {0.99, 0.995, 0.999, 0.9995, 0.9999}；门控 T（主）、T+rep（附）；RF = a1 同款混合流 RF （n_estimators=200, seed=0, n_jobs=1，训练桶 4403 = pos 2982 + neg 1421）
- 先验 IDs=27；良性训练半（nA）桶数=254；良性测试半（nB）桶数=507（非空 254）
- 各 capture（非空桶，any 标签）：

| capture | 总桶 T | 非空 | 训练桶 | 测试桶 | 攻击中位切点(s) | 丢弃跨切点桶 |
|---|---:|---:|---:|---:|---:|---:|
| dos | 2833 | 2811 | 1203 | 1607 | 1203.5 | 1203 |
| fuzzy | 5488 | 2950 | 923 | 2026 | 923.3 | 923 |
| gear | 8020 | 2433 | 992 | 1440 | 992.7 | 992 |
| rpm | 10180 | 2436 | 1031 | 1404 | 1031.5 | 1031 |

## 2. q=0.999 对齐（验收门）

| 指标 | 实测 | 验收 | Δ | 结果（±0.002） |
|---|---:|---:|---:|---|
| coverage (T, pooled) | 0.998449 | 0.9984 | 4.9e-05 | PASS ✅ |
| invocation (T, pooled) | 0.496989 | 0.497 | -1.1e-05 | PASS ✅ |
| cascade_f1 (T, pooled) | 0.997045 | 0.997 | 4.5e-05 | PASS ✅ |
| cascade_fpr (T, pooled) | 0.0 | 0.0 | 0.0 | PASS ✅ |
| gate_fpr (T, pooled) | 0.0 | 0.0 | 0.0 | PASS ✅ |

- pooled 负类计数 = 3253（验收口径 0/3253）→ PASS；cascade FP = 0
- 阈值指纹 vs a1_intact.json.meta：novel=1.000000e-06、cnt_med=102.0、rep_med=1.0、nA=254、nB=507、IDs=27 → 全部逐位一致 PASS
- 逐 capture 计数 vs a1 JSON（intact_rf|T|cascade|any, q=0.999）：dos EXACT；fuzzy EXACT；gear EXACT；rpm EXACT

## 3. 与 a1_intact.py 的实现差异

**口径差异：无。** 特征/切分/空桶/门控公式/RF 训练逐行同源（fit_rf、bucket_labels、stream 原样复制；阈值公式同式参数化）。两处与本任务无关的分支跳过，对曲线数值零影响：
1. 未加载 OTIDS 三个跨库 capture（曲线只评 CH 四 capture；OT 不参与 rf_intact 训练）；
2. 未训练 legacy RF（曲线只用 rf_intact；legacy 对照在任务 B 中直接读 a1 JSON）。
证据：q=0.999 时逐 capture 计数与 a1_intact.json 逐位一致（见 §2 末行），阈值指纹逐位一致。

## 4. 任务 B 摘要（per-capture 区间）

- 只读 `out/a1/a1_intact.json` 三个 key（主/gate_only/legacy 对照），未跑新计算；
- Wilson 95% CI（z=1.96）对 FPR 与 coverage；整数重建校验：全部通过；
- 15 行 = 3 key × (4 capture + pooled)。CI 列名为 fpr_ci_lo/hi、cov_ci_lo/hi（任务单只写 ci_lo/ci_hi，因需区分两个指标，特此注明）。
- 无异常。

## 5. 交付文件（本目录）与 sha256

| 文件 | sha256 |
|---|---|
| curve.csv | `715cb44d6f28db090111c0bb4ddc139ba4efe3f9a122d2f59f55d2990a0f2d5e` |
| curve.json | `b883e76c8e675c8f14bef4735517c9904e138b7e0633b0339300a058e0e88749` |
| curve.png | `8414af7f35b5cf0cd007e33607d97b36f1d524c9905b3955298a6c62ed0b0825` |
| per_capture.csv | `0c16861826abaaca5a7f716773396fd55e51d94143b1fe03b47a5b0b0c92b1b2` |
| per_capture.md | `46663b38ef93ea200d0c415cc7999d7238c2efb4066e706774eabd2b5c893c18` |
| c1_curve.py | `66b55fa6fc3ced86cd8ad7740261629859a7f4430d345fce745f2922ef71dc47` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c1_curve`（任务单 §6 路径；与本目录逐字节一致，由运行方复制，见会话记录）。

## 6. pooled 行手算说明

- 计数列（n/pos/neg/tp/fp/fn/tn/gate_tp/gate_fp）：pooled = 四 capture 直接相加；
- 比率列由 pooled 计数派生：coverage=gate_tp/pos、gate_fpr=gate_fp/neg、cascade_recall=tp/pos、cascade_fpr=fp/neg、cascade_f1=2PR/(P+R)（P=tp/(tp+fp), R=tp/(tp+fn)）、invocation=(gate_tp+gate_fp)/n；
- gate_tp = P(gate=1, y=1) 计数（coverage 分子）、gate_fp = P(gate=1, y=0) 计数（gate_fpr 分子）——比任务单最低列集多出这两列，为使 pooled 比率可由 CSV 手算复现。

## 7. 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c1_curve\c1_curve.py" --align-only   # 先对齐
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c1_curve\c1_curve.py"             # 对齐通过后全量
```

## 8. 曲线形态与解读（q 敏感性，基于本次实测）

- **T 门在 q ∈ [0.99, 0.9999] 全区间 pooled 指标不变**：invocation 恒 49.70%（区间 [49.6989%, 49.6989%]）、cascade_f1 恒 0.9970、良性 0/3,253。机理：①良性训练半 novel_rate 的 0.99–0.9999 分位均为 0，阈值落到 1e-6 下限 → 任何含新 ID 帧的桶必触发；②良性各 ID 秒计数高度集中（cnt 阈值中位数五档均为 102，per-ID 计数阈值在五档 q 间移动 ≤1 帧）。⇒ 该区间内曲线退化为一个工作点：q=0.999 不是挑出来的点，是对 q 结构性不敏感。
- **T+rep 同样近乎平坦**：invocation 98.80%–98.86%、gate_fpr 97.63%–97.76%（门几乎全开，判别由 RF 完成；cascade_fpr 恒 [0.52%, 0.52%]，与回单 §3.2 的 98.8% 调用率/0.52% FPR 一致）。
- 若需要真正“动起来”的 invocation–recall 权衡曲线，须扫 novel_rate 下限或 cnt 阈值绝对偏移，属改口径，超出本任务单范围（§8.3 禁改口径）。

## 9. 异常与备注

- 无未解决异常；运行日志见 run.log（含对齐-only 会话与本次全量会话）。
- 资源：一次只持有一个 parquet（del + gc.collect），峰值内存见文首。
