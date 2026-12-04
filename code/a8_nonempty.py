# -*- coding: utf-8 -*-
"""A8：把"严格非空总体"（strict nonempty）脚本化，复核 Table II 的 OTIDS 0.9984 / 0.00192

协议与 rf_baseline_v9 相同（v9：良性前半 + 攻击帧前半训练；后半测试），
唯一增加：记录每个桶的帧数，分别按"含空桶"和"仅非空桶"报告指标。
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import WORKSPACE, CH, OT, outpath, read_can, metrics, jdump, log

sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features
from sklearn.ensemble import RandomForestClassifier

LOGP = outpath('out', 'a8', 'a8_run.log')


def phase_split(df, frac=0.5):
    d = df.sort_values('ts').reset_index(drop=True).copy()
    d['ts'] = d['ts'] - d['ts'].min()
    trs, tes = [], []
    for lab in [0, 1]:
        s = d[d.label == lab]
        if len(s) == 0:
            continue
        cut = s.ts.quantile(frac)
        trs.append(s[s.ts <= cut]); tes.append(s[s.ts > cut])
    return pd.concat(trs, ignore_index=True).sort_values('ts'), pd.concat(tes, ignore_index=True).sort_values('ts')


def feats(d, ids, nom, pmt, win=1.0):
    X, y, _ = segment_features(d, ids, nom, pmt, 'x', win=win)
    b = (d.ts.values // win).astype(np.int64)
    T = int(b.max()) + 1
    tot = np.bincount(b, minlength=T)
    return X, y, tot[:len(X)]


def run(lib, normal_name, attack_files):
    nrm = read_can(os.path.join(lib, normal_name))
    nrmA, nrmB = phase_split(nrm)
    nom, pmt = build_nominal(nrmA)
    ids = benign_ids(nom)
    trs, tes = [], []
    for fn, src in attack_files:
        d = read_can(os.path.join(lib, fn))
        dA, dB = phase_split(d)
        trs.append(feats(dA[dA.label == 1], ids, nom, pmt))
        tes.append(feats(dB[dB.label == 1], ids, nom, pmt))
        del d, dA, dB
    trs.append(feats(nrmA, ids, nom, pmt))
    tes.append(feats(nrmB, ids, nom, pmt))
    Xtr = np.concatenate([t[0] for t in trs]); ytr = np.concatenate([t[1] for t in trs])
    Xte = np.concatenate([t[0] for t in tes]); yte = np.concatenate([t[1] for t in tes])
    tot = np.concatenate([t[2] for t in tes])
    pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
    rng = np.random.default_rng(0)
    nsel = min(len(neg), max(len(pos), 3000))
    sel = np.concatenate([pos, rng.choice(neg, size=nsel, replace=False)]); rng.shuffle(sel)
    rf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr[sel], ytr[sel])
    yp = rf.predict(Xte)
    out = {}
    for tag, m in [('all_buckets', np.ones(len(yte), bool)), ('nonempty', tot > 0)]:
        out[tag] = metrics(yte[m], yp[m])
        out[tag]['empty_share'] = float((~m).mean())
    log(f'  {os.path.basename(lib)}/{normal_name}: 总桶={len(yte)} 空桶={int((tot==0).sum())} '
        f'({(tot==0).mean()*100:.1f}%)', LOGP)
    log(f'    含空桶   F1={out["all_buckets"]["F1"]} FPR={out["all_buckets"]["FPR"]} '
        f'TP={out["all_buckets"]["tp"]} FP={out["all_buckets"]["fp"]} TN={out["all_buckets"]["tn"]}', LOGP)
    log(f'    仅非空   F1={out["nonempty"]["F1"]} FPR={out["nonempty"]["FPR"]} '
        f'TP={out["nonempty"]["tp"]} FP={out["nonempty"]["fp"]} TN={out["nonempty"]["tn"]}', LOGP)
    return out


def main():
    t0 = time.time()
    log('A8 strict nonempty 复算', LOGP)
    res = {}
    res['CH'] = run(CH, 'normal.parquet',
                    [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'),
                     ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')])
    res['OTIDS'] = run(OT, 'attack_free.parquet',
                       [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'),
                        ('impersonation.parquet', 'impersonation')])
    res['elapsed_s'] = round(time.time() - t0, 1)
    jdump(res, outpath('out', 'a8', 'a8_nonempty.json'))
    log('A8-DONE', LOGP)


if __name__ == '__main__':
    main()
