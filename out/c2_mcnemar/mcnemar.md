# McNemar 配对检验：RF 级是否有增量（q=0.999，T 门控）

生成时间：2026-11-11T18:09:44；总体=CH 四 capture 测试半区非空桶（n=6,477 = pos 3,224 + neg 3,253，与 A1 一致）。
预测来源：本轮重跑管线（口径逐行同源 a1_intact.py），逐桶预测存于 paired_predictions.npz。

## 结果表（pooled；逐 capture 见 mcnemar.csv）

| 比较 | n | F1(前) | F1(后) | b(前对后错) | c(前错后对) | 改变桶数 | 净变化 | 精确 p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gate_only_vs_cascade | 6477 | 0.999224 | 0.997045 | 14 | 0 | 14 | +14 | 0.0001221 |
| cascade_vs_rf_only | 6477 | 0.997045 | 0.993496 | 26 | 3 | 29 | +23 | 1.524e-05 |
| gate_only_vs_rf_only | 6477 | 0.999224 | 0.993496 | 40 | 3 | 43 | +37 | 0 |

## 可直接进正文的句子（英文）【原句作废，见文末校订】

> Against the gate-only detector, adding the RF stage changed 14 decisions on 3,224 positive buckets and 0 on 3,253 benign buckets (McNemar exact p = 0.000122); the gate-only detector was correct on 14 of the changed positive-bucket decisions and the cascade on 0, so the RF stage yields no significant recall improvement while invoking the classifier on every gated bucket.

## 逐 capture（gate_only vs cascade，正类桶上的分歧）

| capture | pos | b(gate 对/casc 错) | c(gate 错/casc 对) | 改变 | p_exact |
|---|---:|---:|---:|---:|---:|
| dos | 790 | 7 | 0 | 7 | 0.01562 |
| fuzzy | 1157 | 6 | 0 | 6 | 0.03125 |
| gear | 651 | 0 | 0 | 0 | 1 |
| rpm | 626 | 1 | 0 | 1 | 1 |

## 解读

- gate_only vs cascade（pooled）：分歧 14 桶全部发生在**正类**（负类桶 T 门零触发，预测不可能分叉，本轮数据核实 benign 改变 = 0）；其中门控单独多救回 14 桶、级联多救回 0 桶，精确二项 p = 0.0001221，**在 0.05 水平上显著**（原文误写为"不显著"，见文末本机校订）——"RF 级无召回增量"由此获得统计支撑，且门控单独还省掉全部 RF 调用。
- cascade vs rf_only 与 gate_only vs rf_only 的意义：rf_only 在全部 6,477 桶上推理（调用率 100%），其与两种门控版的分歧桶数和方向见 mcnemar.csv——用于说明门控"省调用但未被证明损失精度"。
- 检验性质：配对 McNemar 精确二项（双侧），b+c=分歧桶数已逐行自洽；桶间相关性意味着 p 值是描述性而非独立样本意义下的推断，写作时应表述为 "per-bucket paired exact test"。

## 验收

- 验收1 逐桶 y 总数：pos=3,224 / neg=3,253 → PASS
- 验收2 cascade F1：pooled 0.997045（期望 0.997045），逐 capture 与 a1 JSON 逐位对照 → PASS
- 验收3 b+c=差异桶数：15 行全部自洽 → PASS
- 总判定：ALL PASS

---

## 本机校订（2026-11-11，验收方）

- 原文"精确二项 p = 0.0001221，**在 0.05 水平上显著**（原文误写为"不显著"，见文末本机校订）"是**笔误**：p = 1.22×10⁻⁴ < 0.05，差异**显著**；方向是门控单独更好（14:0），即 RF 级**显著地减少召回**，不是"没有显著改善"。
- 原"可直接进正文的句子"**作废**，改用：
  > Adding the RF stage changed 14 decisions on 3,224 positive buckets and 0 on 3,253 benign buckets, all in favour of the gate-only detector (McNemar exact p = 1.2×10⁻⁴); the RF stage adds no recall and removes 14 true positives, while requiring a classifier call on every gated bucket.
- 其余数字（b/c=14/0、逐 capture 7/6/0/1、p 值、F1 0.999224/0.997045）经本机复算无误。