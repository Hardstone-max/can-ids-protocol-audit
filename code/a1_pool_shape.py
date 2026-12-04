# -*- coding: utf-8 -*-
"""A1 前置：看每个 capture 按 1 s 切桶后的类别构成，决定混合流评估怎么分池。"""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common_lean import CH, OT, read_can, outpath, log

LOGP = outpath('out', 'a1', 'a1_pre.log')
rows = []
for lib, libname, files in [(CH, 'CH', ['dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']),
                            (OT, 'OT', ['dos', 'fuzzy', 'impersonation'])]:
    for fn in files:
        d = read_can(os.path.join(lib, fn + '.parquet'), columns=['ts', 'id', 'label'])
        d = d.sort_values('ts', kind='mergesort')
        ts = d.ts.values - d.ts.values[0]
        lab = d.label.values
        b = (ts // 1.0).astype(np.int64)
        T = int(b.max()) + 1
        tot = np.bincount(b, minlength=T)
        att = np.bincount(b[lab == 1], minlength=T)
        nonempty = tot > 0
        maj = (att * 2 > tot) & nonempty
        anyb = (att > 0)
        # 攻击帧的时间跨度占比
        at = ts[lab == 1]
        rows.append(dict(lib=libname, cap=fn, T=T, nonempty=int(nonempty.sum()),
                         empty=int((~nonempty).sum()), any_attack=int(anyb.sum()),
                         maj_attack=int(maj.sum()), benign=int((nonempty & ~anyb).sum()),
                         atk_span_s=round(float(at.max() - at.min()), 1) if len(at) else 0,
                         cap_span_s=round(float(ts.max()), 1)))
        log(f'{libname}/{fn:14s} T={T:>6} 非空={nonempty.sum():>6} 空={int((~nonempty).sum()):>5} '
            f'any攻击桶={anyb.sum():>6} 多数攻击桶={maj.sum():>6} 良性桶={int((nonempty & ~anyb).sum()):>6} '
            f'攻击跨度={at.max()-at.min():.0f}s/{ts.max():.0f}s', LOGP)
        del d
import json
with open(outpath('out', 'a1', 'a1_pool_shape.json'), 'w', encoding='utf-8') as f:
    json.dump(rows, f, ensure_ascii=False, indent=1)
