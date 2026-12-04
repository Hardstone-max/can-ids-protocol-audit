# C3-D 运行报告：独立复核"带门控的消融"

- 生成时间：2026-11-11T19:43:55；耗时 29.1s；峰值内存 实测 1992 MiB
- 环境：python 3.11.17 / sklearn 1.9.1 / numpy 2.4.6；n_jobs=1；未联网
- 做了什么：按任务单 D 步骤 1–6 从 prior_features 独立重写（不复用 a3_baselines.py 及其输出）：RF_A 负类=仅 254 个良性A 桶、正类=四 capture 训练半攻击桶；门控=A1 同式（q0.999）；四 capture 测试半区逐 capture 报门控/级联计数；pooled 由计数相加。
- 验收：①gate_on_neg 全 0 PASS；②pooled 计数可加 PASS；③与本机 a3 full_negA_only_gated 逐项一致（tp 3219/fp 0/fn 5/tn 3253/F1 0.999224/P 1.0/R 0.998449/FPR 0）PASS。总判定 ALL PASS。
- 与验收值/任务单的偏差：任务单引述"训练桶数 3,203 = 254 + 2,949 左右"与本机 a3_run.log 实际（pos=2982 neg=254 → 3,236）不符，系任务单笔误；本复核结果与 a3 实际记录逐位一致（见 ablation.md 对照表）。
- 异常：无。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| ablation.csv | `c7227ef44b05a4f6b426a83e922cf81488c848d92a6c4af8965b59d3aca651ba` |
| ablation_pooled.csv | `48cdc4196440e578af9c0652384d9c533e99be7f0fc6e6d5acd88a4af83476f5` |
| ablation.md | `cf038898695ae7607078826650b74b02b2dcce25c2106399d4b428169152ce98` |
| c3_gate_ablation.py | `cb6ef7a9c47756fd75259a04d50f8641b15f372ebf5347146fb97bbb25ea860a` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c3_gate_ablation`（任务单 §输出；由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c3_gate_ablation\c3_gate_ablation.py"
```
