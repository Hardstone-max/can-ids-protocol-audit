# C3-A 运行报告：ROAD masquerade LOCO（E6）

- 生成时间：2026-11-11T20:06:04；总耗时 642.2s；峰值内存 实测 1773 MiB
- 环境：python 3.11.17 / numpy 2.4.6 / pandas 3.0.6 / sklearn 1.9.1；n_jobs=1；未联网
- 做了什么：①A0 用 v7_masquerade.py 池化协议逐行复现（唯一差异 n_jobs 8→1，等价）；②A1 在 13 个 masquerade capture 内分别提因果特征（状态每 capture 重置）；③A2 LOCO 13 折 × 3 特征组（all/nonpayload/payload），训练=其余 12 capture，neg 下采样 min(neg, max(pos_total,2000)) rng(0)，RF 200 树 seed 0；④A3 per-capture + pooled（计数相加）+ min–max + 解读。
- A0 复现结果（±0.001 门）：

| 特征组 | 实测 F1 | 期望 | Δ | 结果 |
|---|---:|---:|---:|---|
| all | 0.926898 | 0.9269 | -2e-06 | PASS |
| nonpayload | 0.610492 | 0.6105 | -8e-06 | PASS |
| payload | 0.981825 | 0.9818 | 2.5e-05 | PASS |
- 指纹：IDs=106（期望 106）、capture 数=13（期望 13）、合并特征阵 744400 帧 × 320 维。
- LOCO pooled（计数相加）：

| 特征组 | n | pos | neg | tp | fp | fn | tn | F1 | P | R | FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | 744400 | 30728 | 713672 | 30633 | 5902 | 95 | 707770 | 0.910843 | 0.838456 | 0.996908 | 0.00826991 |
| nonpayload | 744400 | 30728 | 713672 | 29185 | 26810 | 1543 | 686862 | 0.673063 | 0.521207 | 0.949785 | 0.03756628 |
| payload | 744400 | 30728 | 713672 | 29995 | 5330 | 733 | 708342 | 0.90821 | 0.849115 | 0.976146 | 0.00746842 |
- 与验收值的偏差：无（A0 三值全过）。异常：无。
- 结论指向：见 loco.md §解读/§建议（payload 优势是否存活的最终数字以 loco_pooled.csv 为准）。
- 交付文件 sha256：

| 文件 | sha256 |
|---|---|
| loco_per_capture.csv | `b053705df83c8e19bf30678741c7dd4b95aad9adc756733b9e0b6e507edca2e3` |
| loco_pooled.csv | `57ddbc3ca657156bca4e44236c137d8d80023c206e7c839cd18bb60a9b679306` |
| loco.md | `af20ca6df9d328769b9f09ba4255def6519f504a7926782d71a7b0e3c8d7baea` |
| c3_road_loco.py | `41a5b195a7c06bcd24564f988eb280d51b34ee7def552a6e4ff19181bfe2b9d5` |

镜像副本：`D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\out\c3_road`（任务单 §输出；由运行方复制，逐字节一致）。

## 复跑命令

```powershell
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c3_road\c3_road_loco.py" --phase a0    # 先过复现门
& "E:\SCI\miniconda3\envs\canids\python.exe" "D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109\门控曲线与per-capture区间_GML\out\c3_road\c3_road_loco.py"          # 全程（A0 门 + LOCO）
```
