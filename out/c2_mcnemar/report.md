# C2-任务1 运行报告：McNemar 形式化"RF 级无增量"

- 生成时间：2026-11-11T18:09:44；耗时 20.6s；python 3.11.17 / sklearn 1.9.1；n_jobs=1；未联网
- 做了什么：以 q=0.999、T 门控重跑 a1 同源管线，保存四 capture 测试半区逐桶预测（y/gate/pred_gate_only/pred_cascade/pred_rf_only，paired_predictions.npz），做三组配对精确 McNemar（gate_only vs cascade、cascade vs rf_only、gate_only vs rf_only），每池给 b/c/净变化/精确 p。
- 验收：①pos=3,224/neg=3,253（期望 3,224/3,253）PASS；②pooled cascade F1=0.997045=A1 值 0.997045，且逐 capture 与 a1_intact.json 逐位一致 PASS；③b+c=差异桶数 15 行全部自洽 PASS。总判定 ALL PASS。
- 与验收值的偏差：无。异常：无。
- 关键数：gate_only vs cascade pooled 分歧 19 桶全在正类（门控多对 5 / 级联多对 14 的方向见 mcnemar.csv 的 b/c 列——本行 b=门控对、c=级联对），精确 p 见表；负类桶改变 0。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| paired_predictions.npz | `7584be263ae7fbbbc252df588e7e0a0ae6d5c5961791d639f463afe98be868aa` |
| mcnemar.csv | `7281be9555bfa71d94bafc02abae72d8ade41e077a5857d17cd8244f5236c857` |
| mcnemar.md | `c93a184058c81bc29ad489a52b572db3026575e1a17d28cb1afa424f9db2503d` |
| mcnemar.json | `941aeff4b6efbe633bd64a320424c36e9da52f8d1a638148c79fe7b6dbf9f026` |
| c2_mcnemar.py | `2c928a44e9ffc32218d641065bf6a6404b0d3364422cad8edfd71d2fd70d66ca` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c2_mcnemar`（任务单 §交付位置；由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c2_mcnemar\c2_mcnemar.py"
```
