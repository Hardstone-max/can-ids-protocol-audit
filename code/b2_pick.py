# -*- coding: utf-8 -*-
"""B2 选段：为每个攻击录制找"攻击帧最密"的 60 s 窗口，供原始节拍回放。"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, outpath, read_can, jdump

res = {}
for fn in ['dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']:
    d = read_can(os.path.join(CH, fn + '.parquet'), columns=['ts', 'label'])
    d = d.sort_values('ts')
    t0 = float(d.ts.iloc[0]); ts = d.ts.values - t0; span = float(ts[-1])
    lab = d.label.values
    W = 60.0
    nb = int(span // W) + 1
    cnt = np.zeros(nb + 1)
    tot = np.zeros(nb + 1)
    b = (ts // W).astype(int)
    np.add.at(cnt, b[lab == 1], 1)
    np.add.at(tot, b, 1)
    k = int(np.argmax(cnt))
    res[fn] = dict(span_s=round(span, 1), best_window_start_s=round(k * W, 1),
                   best_window_frac=round((k * W) / span, 4),
                   attack_frames_in_window=int(cnt[k]), total_frames_in_window=int(tot[k]),
                   attack_share=round(float(cnt[k] / max(tot[k], 1)), 4),
                   windows=int(nb))
    print(fn, res[fn])
jdump(res, outpath('out', 'b2', 'b2_windows.json'))
