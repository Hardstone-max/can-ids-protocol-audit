# -*- coding: utf-8 -*-
"""B1 结果分析：把 STATS 序列转成每秒 rx/anom 增量，看告警是均匀还是聚集。"""
import os, re, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath, jdump

f = outpath('out', 'b1', 'b1_b1_full_v2_stats.txt')
pat = re.compile(r'STATS rx=(\d+) anom=(\d+)')
rows = []
for ln in open(f, encoding='utf-8', errors='replace'):
    m = pat.search(ln)
    if m:
        rows.append((int(m.group(1)), int(m.group(2))))
print('STATS 条数', len(rows))
rx = np.array([r[0] for r in rows]); an = np.array([r[1] for r in rows])
drx = np.diff(rx); dan = np.diff(an)
print('rx 增量合计', int(drx.sum()), ' anom 增量合计', int(dan.sum()))
print('rx/s 中位', float(np.median(drx)), ' anom 非零秒数', int((dan > 0).sum()))
idx = np.where(dan > 0)[0]
for i in idx[:20]:
    print(f'  第 {i+1:>3} 个采样间隔: rx={drx[i]:>5} anom={dan[i]:>4}  → 该秒告警率={dan[i]/max(drx[i],1):.4f}')
res = dict(n_stats=len(rows), rx_total=int(drx.sum()), anom_total=int(dan.sum()),
           seconds_with_alarm=int((dan > 0).sum()),
           per_second=[dict(i=int(i + 1), rx=int(drx[i]), anom=int(dan[i])) for i in idx])
jdump(res, outpath('out', 'b1', 'b1_alarm_profile.json'))
