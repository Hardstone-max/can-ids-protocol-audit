# ROAD masquerade LOCO 结果（leave-one-capture-out，13 折 × 3 特征组）

生成时间：2026-11-11T20:06:04。口径：因果帧级特征（capture 内提、历史状态每 capture 重置）；prior 同 v7（ambient basic_short 前 60s，106 ID）；标签=注入区间内伪造 ID 帧 vs 同区间其余帧；训练=其余 12 capture（neg 下采样到 max(pos_total, 2000)，rng(0)）；RF 200 树 seed 0 n_jobs=1。A0 复现门先通过（见 report.md）。

## pooled 对照（A0 池化 vs LOCO）

| 特征组 | A0 池化 F1 | LOCO pooled F1 | Δ | LOCO F1 min–max | LOCO P pooled | LOCO R pooled | LOCO FPR pooled |
|---|---:|---:|---:|---|---:|---:|---:|
| all | 0.9269 | 0.910843 | -0.0161 | [0.0, 1.0] | 0.838456 | 0.996908 | 0.00826991 |
| nonpayload | 0.6105 | 0.673063 | 0.0626 | [0.0, 0.735285] | 0.521207 | 0.949785 | 0.03756628 |
| payload | 0.9818 | 0.90821 | -0.0736 | [0.0, 1.0] | 0.849115 | 0.976146 | 0.00746842 |

### pooled（由 13 行计数手算相加）

| featset | capture | n | pos | neg | tp | fp | fn | tn | F1 | P | R | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | pooled(13 折计数相加) | 744400 | 30728 | 713672 | 30633 | 5902 | 95 | 707770 | 0.910843 | 0.838456 | 0.996908 | 0.00826991 |
| nonpayload | pooled(13 折计数相加) | 744400 | 30728 | 713672 | 29185 | 26810 | 1543 | 686862 | 0.673063 | 0.521207 | 0.949785 | 0.03756628 |
| payload | pooled(13 折计数相加) | 744400 | 30728 | 713672 | 29995 | 5330 | 733 | 708342 | 0.90821 | 0.849115 | 0.976146 | 0.00746842 |

### per-capture（13 折测试集）

| featset | capture | n | pos | neg | tp | fp | fn | tn | F1 | P | R | FPR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| all | correlated_signal_attack_1_masquerade | 49887 | 2086 | 47801 | 2086 | 2085 | 0 | 45716 | 0.666773 | 0.50012 | 1.0 | 0.04361833 |
| nonpayload | correlated_signal_attack_1_masquerade | 49887 | 2086 | 47801 | 1609 | 2072 | 477 | 45729 | 0.558002 | 0.437109 | 0.771333 | 0.04334637 |
| payload | correlated_signal_attack_1_masquerade | 49887 | 2086 | 47801 | 2086 | 1755 | 0 | 46046 | 0.703897 | 0.543088 | 1.0 | 0.03671471 |
| all | correlated_signal_attack_2_masquerade | 51179 | 2139 | 49040 | 2139 | 2137 | 0 | 46903 | 0.666875 | 0.500234 | 1.0 | 0.04357667 |
| nonpayload | correlated_signal_attack_2_masquerade | 51179 | 2139 | 49040 | 1670 | 2116 | 469 | 46924 | 0.563713 | 0.441099 | 0.780739 | 0.04314845 |
| payload | correlated_signal_attack_2_masquerade | 51179 | 2139 | 49040 | 2139 | 1954 | 0 | 47086 | 0.686457 | 0.5226 | 1.0 | 0.03984502 |
| all | correlated_signal_attack_3_masquerade | 30230 | 1263 | 28967 | 1263 | 1262 | 0 | 27705 | 0.666843 | 0.500198 | 1.0 | 0.04356682 |
| nonpayload | correlated_signal_attack_3_masquerade | 30230 | 1263 | 28967 | 865 | 1263 | 398 | 27704 | 0.510174 | 0.406485 | 0.684877 | 0.04360134 |
| payload | correlated_signal_attack_3_masquerade | 30230 | 1263 | 28967 | 1263 | 1218 | 0 | 27749 | 0.674679 | 0.509069 | 1.0 | 0.04204785 |
| all | max_engine_coolant_temp_attack_masquerade | 10030 | 43 | 9987 | 0 | 418 | 43 | 9569 | 0.0 | 0.0 | 0.0 | 0.04185441 |
| nonpayload | max_engine_coolant_temp_attack_masquerade | 10030 | 43 | 9987 | 0 | 742 | 43 | 9245 | 0.0 | 0.0 | 0.0 | 0.07429659 |
| payload | max_engine_coolant_temp_attack_masquerade | 10030 | 43 | 9987 | 0 | 403 | 43 | 9584 | 0.0 | 0.0 | 0.0 | 0.04035246 |
| all | max_speedometer_attack_1_masquerade | 58926 | 2443 | 56483 | 2440 | 0 | 3 | 56483 | 0.999386 | 1.0 | 0.998772 | 0.0 |
| nonpayload | max_speedometer_attack_1_masquerade | 58926 | 2443 | 56483 | 2426 | 1971 | 17 | 54512 | 0.709357 | 0.55174 | 0.993041 | 0.03489546 |
| payload | max_speedometer_attack_1_masquerade | 58926 | 2443 | 56483 | 2427 | 0 | 16 | 56483 | 0.996715 | 1.0 | 0.993451 | 0.0 |
| all | max_speedometer_attack_2_masquerade | 75078 | 3139 | 71939 | 3139 | 0 | 0 | 71939 | 1.0 | 1.0 | 1.0 | 0.0 |
| nonpayload | max_speedometer_attack_2_masquerade | 75078 | 3139 | 71939 | 3121 | 2493 | 18 | 69446 | 0.713127 | 0.555932 | 0.994266 | 0.03465436 |
| payload | max_speedometer_attack_2_masquerade | 75078 | 3139 | 71939 | 3137 | 0 | 2 | 71939 | 0.999681 | 1.0 | 0.999363 | 0.0 |
| all | max_speedometer_attack_3_masquerade | 146001 | 6107 | 139894 | 6103 | 0 | 4 | 139894 | 0.999672 | 1.0 | 0.999345 | 0.0 |
| nonpayload | max_speedometer_attack_3_masquerade | 146001 | 6107 | 139894 | 6051 | 6044 | 56 | 133850 | 0.664872 | 0.500289 | 0.99083 | 0.04320414 |
| payload | max_speedometer_attack_3_masquerade | 146001 | 6107 | 139894 | 6103 | 0 | 4 | 139894 | 0.999672 | 1.0 | 0.999345 | 0.0 |
| all | reverse_light_off_attack_1_masquerade | 16076 | 672 | 15404 | 672 | 0 | 0 | 15404 | 1.0 | 1.0 | 1.0 | 0.0 |
| nonpayload | reverse_light_off_attack_1_masquerade | 16076 | 672 | 15404 | 670 | 496 | 2 | 14908 | 0.729053 | 0.574614 | 0.997024 | 0.03219943 |
| payload | reverse_light_off_attack_1_masquerade | 16076 | 672 | 15404 | 672 | 0 | 0 | 15404 | 1.0 | 1.0 | 1.0 | 0.0 |
| all | reverse_light_off_attack_2_masquerade | 56688 | 2370 | 54318 | 2367 | 0 | 3 | 54318 | 0.999367 | 1.0 | 0.998734 | 0.0 |
| nonpayload | reverse_light_off_attack_2_masquerade | 56688 | 2370 | 54318 | 2361 | 1812 | 9 | 52506 | 0.721687 | 0.56578 | 0.996203 | 0.03335911 |
| payload | reverse_light_off_attack_2_masquerade | 56688 | 2370 | 54318 | 2313 | 0 | 57 | 54318 | 0.987828 | 1.0 | 0.975949 | 0.0 |
| all | reverse_light_off_attack_3_masquerade | 58191 | 2434 | 55757 | 2433 | 0 | 1 | 55757 | 0.999795 | 1.0 | 0.999589 | 0.0 |
| nonpayload | reverse_light_off_attack_3_masquerade | 58191 | 2434 | 55757 | 2422 | 1791 | 12 | 53966 | 0.72875 | 0.574887 | 0.99507 | 0.03212153 |
| payload | reverse_light_off_attack_3_masquerade | 58191 | 2434 | 55757 | 2422 | 0 | 12 | 55757 | 0.997529 | 1.0 | 0.99507 | 0.0 |
| all | reverse_light_on_attack_1_masquerade | 47659 | 1992 | 45667 | 1992 | 0 | 0 | 45667 | 1.0 | 1.0 | 1.0 | 0.0 |
| nonpayload | reverse_light_on_attack_1_masquerade | 47659 | 1992 | 45667 | 1978 | 1480 | 14 | 44187 | 0.725872 | 0.572007 | 0.992972 | 0.03240852 |
| payload | reverse_light_on_attack_1_masquerade | 47659 | 1992 | 45667 | 1992 | 0 | 0 | 45667 | 1.0 | 1.0 | 1.0 | 0.0 |
| all | reverse_light_on_attack_2_masquerade | 88218 | 3690 | 84528 | 3657 | 0 | 33 | 84528 | 0.995508 | 1.0 | 0.991057 | 0.0 |
| nonpayload | reverse_light_on_attack_2_masquerade | 88218 | 3690 | 84528 | 3676 | 2862 | 14 | 81666 | 0.718811 | 0.562251 | 0.996206 | 0.0338586 |
| payload | reverse_light_on_attack_2_masquerade | 88218 | 3690 | 84528 | 3416 | 0 | 274 | 84528 | 0.961441 | 1.0 | 0.925745 | 0.0 |
| all | reverse_light_on_attack_3_masquerade | 56237 | 2350 | 53887 | 2342 | 0 | 8 | 53887 | 0.998295 | 1.0 | 0.996596 | 0.0 |
| nonpayload | reverse_light_on_attack_3_masquerade | 56237 | 2350 | 53887 | 2336 | 1668 | 14 | 52219 | 0.735285 | 0.583417 | 0.994043 | 0.03095366 |
| payload | reverse_light_on_attack_3_masquerade | 56237 | 2350 | 53887 | 2025 | 0 | 325 | 53887 | 0.925714 | 1.0 | 0.861702 | 0.0 |

## 解读（5 条）

1. **A0 复现门通过**：all/nonpayload/payload = 0.926898/0.610492/0.981825 ±0.001 内逐项命中（指纹 106 ID、13 capture 一致）——LOCO 与 v7 同口径可比。
2. **payload-only 优势在 LOCO 下保留**：pooled F1 从池化协议 0.9818 变为 0.90821（Δ = -0.0736）。13 折 pooled 仍 ≥0.8
3. **拖后腿的 capture（payload F1 最差三个）**：max_engine_coolant_temp_attack_masquerade F1=0.0（R=0.0, FPR=0.04035246）；correlated_signal_attack_3_masquerade F1=0.674679（R=1.0, FPR=0.04204785）；correlated_signal_attack_2_masquerade F1=0.686457（R=1.0, FPR=0.03984502）。
4. **nonpayload 对照**：池化 0.6105 → LOCO pooled 0.673063（Δ = +0.0626，min–max [0.0, 0.735285]）——周期特征在两种协议下同样弱势，仍远低于 payload，方向与 v4 Table VII 的叙事一致。
5. **all 特征组**：池化 0.9269 → LOCO pooled 0.910843（min–max [0.0, 1.0]）——全特征在跨 capture 条件下的表现仍由 payload 通道主导。

## 建议（供作者裁定，不代为决定）

- 总体：payload 优势在 LOCO 下 pooled 仍为 0.90821（>=0.8）、显著高于 nonpayload 0.673063——"payload 通道承载主要判别力"的方向性结论**成立**。
- 但不能只报 pooled，必须与按注入 ID 分解同表披露：注入 ID 0x4e7（1 capture，正类帧合计 43）：payload F1 ∈ [0.0000, 0.0000]；注入 ID 0x6e0（3 capture，正类帧合计 5488）：payload F1 ∈ [0.6747, 0.7039]；注入 ID 0xd0（9 capture，正类帧合计 25197）：payload F1 ∈ [0.9257, 1.0000]。其中 0x4e7（engine coolant）的 43 个注入帧在 LOCO 下全部漏检（F1=0，R=0），而池化协议能检出——因为混池中点切分把该 capture 的另一半帧放进了训练集，属同 capture 泄漏的直接后果；0x6e0（correlated）则是 R=1.0 但 P≈0.5，靠高召回换精度。
- 处置选项：(a) Table VII 保留池化 0.9818 但并列 LOCO 行（pooled 0.90821），per-capture 与按注入 ID 分解表进正文或补充材料；(b) 直接以 LOCO 为主口径改写该段。两案数值均在手，取舍由作者定；无论哪种，v4 已有的 "offline known-target diagnostic" 限定都应保留。

## 验收

- A0 复现 ±0.001：PASS（见 report.md）；
- 每个 fold 测试帧数 = 该 capture 区间帧数：由 A1 逐 capture n 与 per-capture 表一致（True 且逐行 n=len(yte)）；
- pooled 由 13 行计数手算相加：PASS；
- 未调参/未挑 capture/未改标签；结果如实全录。
