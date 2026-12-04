# C4-B 运行报告：HOTO 块边界 purge

- 生成时间：2026-11-11T21:27:06；耗时 55.5s；峰值内存 1866 MiB
- 环境：python 3.11.17 / sklearn 1.9.1；n_jobs=1（原版 8→1 等价）；未联网
- 做了什么：复制 hoto_experiment.py 为本脚本（结果一律写本目录，不写 E:\SCI workspace）；先复跑未 purge 原版作基线（对照主稿现值），再跑 purge 版（按块分段重算特征、跨块间隔样本丢弃）；逐 fold 报 F1/P/R/FPR、正负桶数、丢弃间隔对数、受影响桶数。
- 验收：基线复现 PASS（CH 1.0000/1.0000；OTIDS 0.9957/0.9966）；丢弃>0 PASS；守恒 PASS。总判定 ALL PASS
- 与验收值偏差：无。异常：无（口径定义见 hoto_purge.md——"窗口"=1s 桶，purge 修跨块间隔）。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| hoto_purge.csv | `17b3dc49225bc96f83ab5dba39ce580e9b1d73dc6c5e668cb1f4db223d7e1707` |
| hoto_purge.md | `ade2bc03fb1c0b9348dff0e26bc40d4fa5708ad50fda55011a8c646a2372947a` |
| c4_hoto_purge.py | `2fb3da38c40db50a8dd11a03dceacf7f35828f02533c6ea8b9682b5452c80893` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c4_hoto`（由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c4_hoto\c4_hoto_purge.py"
```
