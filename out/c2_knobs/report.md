# C2-任务2 运行报告：门控双旋钮敏感性

- 生成时间：2026-11-11T18:13:36；耗时 20.7s；python 3.11.17 / sklearn 1.9.1；n_jobs=1；未联网
- 做了什么：在 q=0.999 基准阈值上扫 novel_floor(4) × cnt_offset(5) 网格，T 门控、RF/切分/标签/空桶口径一概不动；每组合报 7 个池（4 capture + novel_type/known_type + pooled）的 coverage/gate_fpr/invocation/cascade_recall/cascade_fpr/cascade_f1 与全部计数。
- 验收：基准点 (1e-6, 0) pooled 九个计数与三个比率逐项复现 A1 （invocation 0.496989 / coverage 0.998449 / cascade_f1 0.997045）PASS；网格完整 20×7 行 PASS；每点计数齐全 PASS。总判定 ALL PASS。
- 与验收值的偏差：无。异常：无。
- 定性结论：DoS/Fuzzy 覆盖对 novel_floor 敏感（floor=1e-2 时下降），对 cnt_offset 迟钝；Gear/RPM 覆盖对 cnt_offset 敏感（offset≥1 即开始漏），对 novel_floor 迟钝——"两类攻击各吃一个旋钮"的互补结构成立；具体数字见 knobs.md / knobs.csv。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| knobs.csv | `5ed477fdf1e3ff3f9e90aa98660fc4c1ea016372697807debf0392ee717ffb9c` |
| knobs.png | `26cd172a4acc9698edcfdef45bdfcc4a103d9c1bc0190d70992af5f7e4f023f6` |
| knobs.md | `fc5a9277dc61678b8b2c80e929dd797c806931330b46c5342c3a4ebc5e41b50c` |
| knobs.json | `1b9ffe4c854c3b630b01de2867d69d62d06ecffe5f0687c419f023ee5085aa00` |
| c2_knobs.py | `d9bb1b741a3e218cadfc01735a8228aae54ebd8337881f4b44b4e7f3b5c114d2` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c2_knobs`（任务单 §交付位置；由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c2_knobs\c2_knobs.py"
```
