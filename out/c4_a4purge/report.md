# C4-D 运行报告：A4 整秒 purge 版

- 生成时间：2026-11-11T21:24:49；耗时 7.0s；峰值内存 1180 MiB
- 环境：python 3.11.17 / sklearn 1.9.1；n_jobs=1；未联网
- 做了什么：复制 a4_transfer.py，唯一改动=良性三段按整秒桶边界重切并丢弃 2 个边界桶（攻击帧行数对半不变），重跑四方向 × source/target 两套阈值，并与 v2（out/a4/a4_transfer.json，只读）逐行对照。
- 验收：丢弃桶>0 PASS（CH/OT 各 2 桶）；CH→OT target purge F1=0.784906、FP=1 vs v2 0.779468/0——差异归因切分变化，逐行见 transfer_purge.md。
- 与验收值偏差：无（本任务为补测，无固定期望值；方向变化如实报告）。异常：无。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| transfer_purge.csv | `ce25f63c42370879c5e0ed6997eb9e13576e9890733bfae284d7758725c30d11` |
| transfer_purge.md | `ecc6106f607259cdf5a9d3cfd6f0e07aeab85bfd2d7552988eb3374fcb5a9564` |
| c4_a4_purge.py | `ef3b5bee05f4c38fd0a96de15bc0d64f07ccff540b228c46db785cd2b55850c1` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c4_a4purge`（由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c4_a4purge\c4_a4_purge.py"
```
