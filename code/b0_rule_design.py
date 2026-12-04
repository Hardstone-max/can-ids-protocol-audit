# -*- coding: utf-8 -*-
"""B0：字节规则的可设计性（离线，不需要板卡）—— 修正版

规则族（均以 normal 前 70% 建画像）
  R0  min/max（现行固件）
  R1  [q0.1, q99.9]
  R2  [q0.1, q99.9] ± 5
  R3  [q1, q99] ± 10
  R4  mean ± 3σ
  R5  min/max，允许每帧至多 1 个字节越界
  R6  逐帧 payload 偏差 |x-μ| 均值 ≤ 良性 q99.9
  R7  R5 或 R6

未知 ID 一律计为异常（与固件一致）。
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log

LOGP = outpath('out', 'b0', 'b0_run.log')
ATT = ['dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']


def build_profile(df):
    prof = {}
    for gid, sub in df.groupby('id'):
        V = sub[F8].values.astype(np.int16)
        prof[int(gid)] = dict(
            mn=V.min(0), mx=V.max(0),
            q001=np.quantile(V, 0.001, axis=0), q999=np.quantile(V, 0.999, axis=0),
            q01=np.quantile(V, 0.01, axis=0), q99=np.quantile(V, 0.99, axis=0),
            mu=V.mean(0), sd=V.std(0) + 1e-6)
    return prof


def eval_set(d, prof, bounds, dev_th):
    """返回 (any_violation, n_bad_bytes, dev)；未知 ID 记 8 字节全违例。"""
    ids = d['id'].values
    V = d[F8].values.astype(np.int16)
    n = len(d)
    cnt = np.zeros(n, np.int16)
    known = np.zeros(n, bool)
    dev = np.full(n, np.inf, np.float32)
    for gid, p in prof.items():
        m = (ids == gid)
        if not m.any():
            continue
        known[m] = True
        lo, hi = bounds[gid]
        bad = (V[m] < lo) | (V[m] > hi)
        cnt[m] = bad.sum(1)
        dev[m] = np.abs(V[m].astype(np.float32) - p['mu']).mean(1)
    cnt[~known] = 8
    return cnt, dev, known


def main():
    t0 = time.time()
    log('B0 字节规则族离线扫描（修正版）', LOGP)
    nrm = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    cut = float(nrm.ts.quantile(0.70))
    ptr, phd = nrm[nrm.ts <= cut], nrm[nrm.ts > cut]
    prof = build_profile(ptr)

    # 偏差阈值：良性训练帧的逐帧偏差 q99.9
    dev_tr = []
    for gid, sub in ptr.groupby('id'):
        if int(gid) in prof:
            dev_tr.append(np.abs(sub[F8].values.astype(np.float32) - prof[int(gid)]['mu']).mean(1))
    dev_th = float(np.quantile(np.concatenate(dev_tr), 0.999))
    log(f'  画像 ID={len(prof)} 训练帧={len(ptr):,} 留出帧={len(phd):,} dev_th={dev_th:.2f}', LOGP)

    B = {}
    B['R0_minmax'] = {i: (p['mn'], p['mx']) for i, p in prof.items()}
    B['R1_q0.1_99.9'] = {i: (p['q001'], p['q999']) for i, p in prof.items()}
    B['R2_q0.1_99.9_p5'] = {i: (p['q001'] - 5, p['q999'] + 5) for i, p in prof.items()}
    B['R3_q1_99_p10'] = {i: (p['q01'] - 10, p['q99'] + 10) for i, p in prof.items()}
    B['R4_mu3sd'] = {i: (np.maximum(p['mu'] - 3 * p['sd'], 0), np.minimum(p['mu'] + 3 * p['sd'], 255)) for i, p in prof.items()}

    sets = {'H_normal_last30': phd}
    for fn in ATT:
        d = read_can(os.path.join(CH, fn + '.parquet'))
        sets[f'A_{fn}'] = d[d.label == 0]
        sets[f'T_{fn}'] = d[d.label == 1]
        del d
    log(f'  数据集就绪 ({time.time()-t0:.0f}s)', LOGP)

    res = {'profile': dict(n_ids=len(prof), train_frames=int(len(ptr)), heldout_frames=int(len(phd)),
                           dev_th=dev_th), 'rows': {}}
    for bname, bounds in B.items():
        row = {}
        for sname, d in sets.items():
            cnt, dev, known = eval_set(d, prof, bounds, dev_th)
            row[sname] = float((cnt > 0).mean())
            if bname == 'R0_minmax':
                row[sname + '__R5'] = float((cnt > 1).mean())
                row[sname + '__R6'] = float((dev > dev_th).mean())
                row[sname + '__R7'] = float(((cnt > 1) | (dev > dev_th)).mean())
        res['rows'][bname] = row
        log(f'  [{bname}] ' + '  '.join(f'{k}={v:.3f}' for k, v in row.items() if not k.endswith(('R5', 'R6', 'R7'))), LOGP)

    jdump(res, outpath('out', 'b0', 'b0_rules.json'))
    print('\n规则          留出良性   跨录制良性(4)                     攻击检出(4)')
    for bname, row in res['rows'].items():
        h = row['H_normal_last30']
        a = [row[f'A_{f}'] for f in ATT]
        t = [row[f'T_{f}'] for f in ATT]
        print(f'{bname:16s} {h:6.3f}   [{",".join(f"{x:5.3f}" for x in a)}]   [{",".join(f"{x:5.3f}" for x in t)}]')
    print('\nR5/R6/R7（基于 min/max 的计数与偏差）')
    r0 = res['rows']['R0_minmax']
    for s in sets:
        print(f'{s:20s} allow1={r0[s+"__R5"]:.3f} dev={r0[s+"__R6"]:.3f} or={r0[s+"__R7"]:.3f}')
    log('B0-DONE', LOGP)


if __name__ == '__main__':
    main()
