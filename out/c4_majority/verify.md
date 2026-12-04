# 任务 C：majority 数字来源核对（verify）

- 复算时间：源 = `out/a1/a1_intact.json`（只读），key = `intact_rf|T|cascade|maj`（固定 T+RF cascade 决策，按 majority>50% 标签重算的逐 capture 计数）。
- 复算式：pooled.pos = Σ pos(capture)；pooled.tp/fp/fn/tn 同理相加；F1 = 2PR/(P+R)，P = tp/(tp+fp)，R = tp/(tp+fn)，FPR = fp/(fp+tn)。

| capture | pos | tp | fp | fn | tn |
|---|---:|---:|---:|---:|---:|
| dos | 514 | 514 | 269 | 0 | 824 |
| fuzzy | 32 | 32 | 1119 | 0 | 875 |
| gear | 0 | 0 | 648 | 0 | 792 |
| rpm | 0 | 0 | 623 | 0 | 781 |
| **pooled** | 546 | 546 | 2659 | 0 | 3272 |

## 与正文对照

| 项 | 复算 | 正文 | 一致？ |
|---|---:|---:|---|
| positives | 546 | 546 | ✅ |
| F1 | 0.291122 → 0.2911 | 0.2911 | ✅ |
| FPR | 0.448322 → 0.4483（44.83%） | 44.83% | ✅ |

**结论：CONFIRMED**。固定 cascade 决策在 majority 标签下：全部 546 个 majority 正类桶都被判为攻击（tp=546=pos、fn=0），同时 2659 个 majority 负类桶被误报（FPR 44.83%）——"relabeling 不改变决策，只改变标签口径"的语义与这三个数自洽。

- 源文件 sha256: `b9f13225b1c43901724737831cfc1bbe781db605dc00a2e931b987d5e66fe9ad`
- 本核对只读已有 JSON，未重跑任何实验。
