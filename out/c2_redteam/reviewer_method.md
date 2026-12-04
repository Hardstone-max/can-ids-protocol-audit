# 审稿意见 A（方法：novelty / matched baseline / 统计 / 单 capture）

**推荐：Major revision。**

**M1 新颖性（Table I、§I）**：自认 empirical study 非新架构，组件皆已有技术，两级筛选属先验（BIDS/LIDS）。
*需答*：把"三总体协议分辨评估框架"立为第一贡献；无需新实验。

**M2 级联第二级（§IV-C、Table V）**：仍用含空桶池 0.9677/0.9744；真实混合流上 RF 级 14 改错/0 改对（McNemar p=1.2e-4），去同录制良性后 FPR=100%。
*需答*：换 intact-mixed 主表并引 McNemar，降级为"门控即最终检测器"。

**M3 单库单环境（Table IV）**：仅 CH；OT→CH 崩溃、跨库门控 FPR=100%，无 capture 级 CI。
*需答*：per-capture 区间进正文并逐表注 scope；补第二库不可行则列 limitation。

**Minor**：① Fig.5(b) 池级 0.238 与 coverage 并排易误读；② Table I ARINC 行过重；③ 未 purge 跨切点桶应在表注提醒。
