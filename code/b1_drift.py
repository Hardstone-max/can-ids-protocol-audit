# -*- coding: utf-8 -*-
"""B1c：定位 B1 末段告警爆发的来源 ID。

画像用 normal 前 70%；看留出段（后 30%）里，各 ID 的逐帧平均偏差
在"前 60 s"与"最后 10 s"之间的变化。
"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump

d = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
cut = float(d.ts.quantile(0.70))
tr, te = d[d.ts <= cut], d[d.ts > cut].copy()
te['ts'] -= te.ts.min()
prof = {int(g): s[F8].values.astype(np.float32).mean(0) for g, s in tr.groupby('id')}

rows = []
for gid, s in te.groupby('id'):
    mu = prof.get(int(gid))
    if mu is None:
        continue
    V = s[F8].values.astype(np.float32)
    dev = np.abs(V - mu).mean(1)
    early = dev[s.ts.values < 60]
    late = dev[s.ts.values > (te.ts.max() - 10)]
    if len(early) < 50 or len(late) < 50:
        continue
    rows.append(dict(id=hex(int(gid)), n=int(len(s)), dev_early=float(early.mean()),
                     dev_late=float(late.mean()), sum_early=float(np.abs(V[s.ts.values < 60] - mu).sum(1).mean()),
                     sum_late=float(np.abs(V[s.ts.values > (te.ts.max() - 10)] - mu).sum(1).mean()),
                     share_late_over_556=float((np.abs(V[s.ts.values > (te.ts.max() - 10)] - mu).sum(1) > 556).mean())))
rows.sort(key=lambda r: -r['sum_late'])
print(f'{"ID":>6} {"n":>7} {"dev_early":>9} {"dev_late":>8} {"sum_late":>8} {"alarm率(末10s)":>12}')
for r in rows:
    print(f'{r["id"]:>6} {r["n"]:>7} {r["dev_early"]:>9.2f} {r["dev_late"]:>8.2f} {r["sum_late"]:>8.1f} {r["share_late_over_556"]*100:>11.2f}%')
jdump(rows, outpath('out', 'b1', 'b1_drift.json'))
