# -*- coding: utf-8 -*-
"""B0b：把"逐帧 payload 偏差"规则做细（比 min/max 更可移植的候选）

对每个 0.999 / 0.9999 / 每 ID 0.999 阈值，报：
  留出良性 FPR、四份跨录制良性 FPR、四类攻击帧检出
未知 ID 单独计为异常（与固件一致），并给出"仅偏差"与"偏差或未知 ID"两种口径。
"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log

LOGP = outpath('out', 'b0', 'b0b_run.log')
ATT = ['dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']


def prof_and_dev(df):
    prof = {}
    for gid, sub in df.groupby('id'):
        V = sub[F8].values.astype(np.float32)
        prof[int(gid)] = V.mean(0)
    return prof


def dev_of(d, prof):
    ids = d['id'].values
    V = d[F8].values.astype(np.float32)
    dev = np.full(len(d), np.inf, np.float32)
    known = np.zeros(len(d), bool)
    for gid, mu in prof.items():
        m = (ids == gid)
        if not m.any():
            continue
        known[m] = True
        dev[m] = np.abs(V[m] - mu).mean(1)
    return dev, known


def main():
    nrm = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    cut = float(nrm.ts.quantile(0.70))
    ptr, phd = nrm[nrm.ts <= cut], nrm[nrm.ts > cut]
    prof = prof_and_dev(ptr)
    dev_tr, _k = dev_of(ptr, prof)
    id_tr = ptr['id'].values

    # 全局阈值
    th999 = float(np.quantile(dev_tr, 0.999))
    th9999 = float(np.quantile(dev_tr, 0.9999))
    # 每 ID 阈值（q99.9），ID 样本不足时回退全局
    th_id = {}
    for gid in prof:
        v = dev_tr[id_tr == gid]
        th_id[gid] = float(np.quantile(v, 0.999)) if len(v) >= 200 else th999

    sets = {'H': phd}
    for fn in ATT:
        d = read_can(os.path.join(CH, fn + '.parquet'))
        sets['A_' + fn] = d[d.label == 0]
        sets['T_' + fn] = d[d.label == 1]
        del d

    rows = {}
    for sname, d in sets.items():
        dev, known = dev_of(d, prof)
        ids = d['id'].values
        th_idv = np.array([th_id.get(int(i), th999) for i in ids])
        rows[sname] = dict(n=int(len(d)), unk=float((~known).mean()),
                           dev999=float((dev > th999).mean()),
                           dev9999=float((dev > th9999).mean()),
                           dev_id=float((dev > th_idv).mean()),
                           dev999_or_unk=float(((dev > th999) | (~known)).mean()),
                           dev_id_or_unk=float(((dev > th_idv) | (~known)).mean()))
        log(f'  {sname:16s} n={len(d):>9,} unk={rows[sname]["unk"]:.4f} '
            f'dev999={rows[sname]["dev999"]:.4f} dev9999={rows[sname]["dev9999"]:.4f} '
            f'devID={rows[sname]["dev_id"]:.4f} +unk={rows[sname]["dev999_or_unk"]:.4f}', LOGP)

    out = dict(th999=th999, th9999=th9999, th_id=th_id, rows=rows)
    jdump(out, outpath('out', 'b0', 'b0b_dev.json'))
    print(f'阈值: q99.9={th999:.2f}  q99.99={th9999:.2f}')
    for k, v in rows.items():
        print(f'{k:16s} n={v["n"]:>9,} unk={v["unk"]:.4f} dev999={v["dev999"]:.4f} '
              f'dev9999={v["dev9999"]:.4f} devID={v["dev_id"]:.4f} devID+unk={v["dev_id_or_unk"]:.4f}')


if __name__ == '__main__':
    main()
