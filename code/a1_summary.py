# -*- coding: utf-8 -*-
"""A1 结果摘要：按协议/门控/模式取 CH 四个 capture 的微平均，并单列良性 B 半区。"""
import json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common_lean import outpath

d = json.load(open(outpath('out', 'a1', 'a1_intact.json'), encoding='utf-8'))
rows = []
for key, per in d['results'].items():
    p = key.split('|')
    v, g, mode = p[0], p[1], p[2]
    lab = p[3] if len(p) > 3 else 'any'
    ch = [c for c in ['dos', 'fuzzy', 'gear', 'rpm'] if c in per]
    if ch:
        agg = {k: sum(per[c][k] for c in ch) for k in ['tp', 'fp', 'fn', 'tn']}
        P = agg['tp'] / max(agg['tp'] + agg['fp'], 1)
        R = agg['tp'] / max(agg['tp'] + agg['fn'], 1)
        F1 = 2 * P * R / max(P + R, 1e-9)
        inv = sum(per[c]['n'] * per[c]['invocation'] for c in ch) / max(sum(per[c]['n'] for c in ch), 1)
        rows.append(dict(protocol=v, gate=g, mode=mode, label=lab, n=sum(per[c]['n'] for c in ch),
                         pos=int(sum(per[c]['pos'] for c in ch)), neg=int(sum(per[c]['neg'] for c in ch)),
                         P=round(P, 4), R=round(R, 4), F1=round(F1, 4),
                         FPR=round(agg['fp'] / max(agg['fp'] + agg['tn'], 1), 5),
                         inv=round(inv, 4), FP=agg['fp'], FN=agg['fn']))
df = pd.DataFrame(rows)
df.to_csv(outpath('out', 'a1', 'a1_summary.csv'), index=False, encoding='utf-8-sig')
pd.set_option('display.width', 200)
print('=== CH 四 capture 微平均（非空桶，测试半区）===')
print(df[df.label == 'any'].sort_values(['protocol', 'gate', 'mode']).to_string(index=False))
print('\n=== 良性 B 半区（507 桶）===')
for key, per in d['results'].items():
    p = key.split('|')
    if p[2] == 'cascade' and 'ch_normal_B' in per:
        r = per['ch_normal_B']
        print(f'{key:28s} inv={r["invocation"]:.4f} FP={r["fp"]} FPR={r["FPR"]}')
