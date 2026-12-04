# 审稿意见 C（统计/严谨性：空桶 / 阈值选择 / CI / 多重比较）

**推荐：Major revision（仅呈现层改动）。**

**M1 口径未落地（Table V）**：仍以 9,600 桶含空桶池报 F1；真实分母 0/3,253 证据在手未换；Table II 双口径与 Table V 旧口径混排。
*需答*：重构 B1 对照+B2 主表，FPR 附负类分母，空桶分解（254+6,003）入表注。

**M2 阈值任意性（式(4)–(6)）**：Q0.999+1、0.5、1e-6 均默认值，未给理由。
*需答*：引在手证据——q 五档逐位不变（novel_rate 良性分位 0+计数饱和）；双旋钮网格：DoS/Fuzzy 归 novel 旋钮、Gear/RPM 归计数旋钮，gate_fpr 全程 0。

**M3 CI 层级**：Wilson 与 McNemar 皆桶级，桶间相关使之为描述性区间而非 capture 级推断。
*需答*：表注统一 "per-bucket, descriptive"；§V 声明无 capture 级重复。

**Minor**：① Table III FPR 双来源（4.879e-5/7e-5）统一或注明；② 0/507 式计数附分母定义；③ 方向性检验声明 exploratory 或 Holm 备注。
