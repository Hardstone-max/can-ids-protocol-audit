# -*- coding: utf-8 -*-
"""A3：matched baselines（E4）

同一个真实混合流总体、同一训练/测试切分、同一阈值 0.5，只换特征子集：
  full(191) / timing(计数+速率+间隔+重复+新ID) / payload(均值+偏差) / 无先验(仅计数+新ID)
外加 gate-only 与 gate+RF 对照（门控阈值仍由良性训练半标定）。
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

LOGP = outpath('out', 'a3', 'a3_run.log')
WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
OT_ATT = [('dos', 'ot_dos'), ('fuzzy', 'ot_fuzzy'), ('impersonation', 'ot_imp')]


def stream(p):
    d = read_can(p).sort_values('ts', kind='mergesort').reset_index(drop=True)
    d['ts'] -= d['ts'].min()
    return d


def labels(d):
    b = (d.ts.values // WIN).astype(np.int64)
    T = int(b.max()) + 1
    tot = np.bincount(b, minlength=T)
    att = np.bincount(b[d.label.values == 1], minlength=T)
    return (att > 0) & (tot > 0), tot > 0


def cols(n, blocks):
    out = []
    for b in blocks:
        out += list(range(b * n, (b + 1) * n))
    return out


def main():
    t0 = time.time()
    log('A3 matched baselines', LOGP)
    nrm = read_can(os.path.join(CH, 'normal.parquet')); nrm['ts'] -= nrm['ts'].min()
    cut = float(nrm.ts.quantile(0.5))
    nA = nrm[nrm.ts <= cut].reset_index(drop=True); nB = nrm[nrm.ts > cut].reset_index(drop=True)
    nom, pmt = build_nominal(nA); ids = benign_ids(nom); n = len(ids)
    XA, _, _ = segment_features(nA, ids, nom, pmt, 'normal')
    XB, _, _ = segment_features(nB, ids, nom, pmt, 'normal')
    neA = np.bincount((nA.ts.values // WIN).astype(np.int64), minlength=len(XA)) > 0
    neB = np.bincount((nB.ts.values // WIN).astype(np.int64), minlength=len(XB)) > 0
    XA = XA[neA]; XB = XB[neB]
    log(f'  IDs={n} 良性训练桶={len(XA)} 测试桶={len(XB)}', LOGP)

    caps = {}
    for fn, tag in CH_ATT:
        d = stream(os.path.join(CH, fn + '.parquet'))
        y, ne = labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn)
        at = d.ts.values[d.label.values == 1]
        cb = int(float(np.median(at)) // WIN)
        bk = np.arange(len(y))
        caps[tag] = dict(X=X, y=y, ne=ne, tr=(bk < cb), te=(bk > cb), src='CH')
        del d
    for fn, tag in OT_ATT:
        d = stream(os.path.join(OT, fn + '.parquet'))
        y, ne = labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn)
        caps[tag] = dict(X=X, y=y, ne=ne, tr=np.zeros(len(y), bool), te=np.ones(len(y), bool), src='OT')
        del d
    log(f'  capture 特征完成 ({time.time()-t0:.0f}s)', LOGP)

    # 训练池（CH 训练半 + 良性 A）
    Xc = [XA]; yc = [np.zeros(len(XA), np.int8)]
    for _, tag in CH_ATT:
        c = caps[tag]; m = c['tr'] & c['ne']
        Xc.append(c['X'][m]); yc.append(c['y'][m].astype(np.int8))
    Xtr = np.vstack(Xc); ytr = np.concatenate(yc)
    pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
    rng = np.random.default_rng(0)
    nsel = min(len(neg), 2 * len(pos))
    sel = np.concatenate([pos, rng.choice(neg, nsel, replace=False)])
    log(f'  训练池: pos={len(pos)} neg={len(neg)} 取样={len(sel)}', LOGP)

    FEATSETS = {
        'full': cols(n, range(7)) + [7 * n, 7 * n + 1],
        'timing': cols(n, [0, 1, 2, 3, 5]) + [7 * n, 7 * n + 1],
        'payload': cols(n, [4, 6]),
        'no_prior': cols(n, [0]) + [7 * n, 7 * n + 1],
    }
    rfs = {}
    for name, cc in FEATSETS.items():
        rf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr[sel][:, cc], ytr[sel])
        rfs[name] = (rf, cc)
        log(f'  RF[{name}] 特征 {len(cc)}', LOGP)

    # 门控
    q = np.quantile(XA[:, list(range(n))], 0.999, axis=0); th_cnt = np.maximum(q, q + 1)
    th_nov = max(float(np.quantile(np.nan_to_num(XA[:, 7 * n + 1]), 0.999)), 1e-6)

    def gate(X):
        return (np.nan_to_num(X[:, list(range(n))]) > th_cnt[None, :]).any(axis=1) | \
               (np.nan_to_num(X[:, 7 * n + 1]) > th_nov)

    def evaluate(mask_key):
        rows = []
        for name, (rf, cc) in rfs.items():
            allY, allP, g_all = [], [], []
            for tag, c in caps.items():
                m = c[mask_key] & c['ne']
                if m.sum() == 0:
                    continue
                X, y = c['X'][m], c['y'][m]
                pred = (rf.predict_proba(X[:, cc])[:, 1] > 0.5).astype(int)
                allY.append(y); allP.append(pred); g_all.append(gate(X))
            y = np.concatenate(allY); p = np.concatenate(allP); g = np.concatenate(g_all)
            mm = metrics(y, p); mm.pop('pos', None); mm.pop('neg', None)
            rows.append(dict(featset=name, n=int(len(y)), pos=int(y.sum()),
                             coverage=float(g[y == 1].mean()) if (y == 1).any() else None,
                             invocation=float(g.mean()), **mm))
        return rows

    # 额外消融：只用 CH 良性训练半做负类（不用攻击录制里的环境正常帧）
    Xpos = np.vstack([caps[t]['X'][caps[t]['tr'] & caps[t]['ne'] & caps[t]['y']] for _, t in CH_ATT])
    Xneg = XA
    Xtr2 = np.vstack([Xneg, Xpos]); ytr2 = np.concatenate([np.zeros(len(Xneg), np.int8), np.ones(len(Xpos), np.int8)])
    rf_A = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr2, ytr2)
    log(f'  消融 RF[full, 负类仅 CH 良性A]: pos={len(Xpos)} neg={len(Xneg)}', LOGP)

    res = {}
    # CH 四 capture 测试半（逐 featset 组装）
    rows_ch = []
    for name, (rf, cc) in rfs.items():
        ys, ps, gs = [], [], []
        for tag in ['dos', 'fuzzy', 'gear', 'rpm']:
            c = caps[tag]; m = c['te'] & c['ne']
            X, yv = c['X'][m], c['y'][m]
            ys.append(yv)
            ps.append((rf.predict_proba(X[:, cc])[:, 1] > 0.5).astype(int))
            gs.append(gate(X))
        y = np.concatenate(ys); p = np.concatenate(ps); g = np.concatenate(gs)
        mm = metrics(y, p); mm.pop('pos', None); mm.pop('neg', None)
        rows_ch.append(dict(featset=name, n=int(len(y)), pos=int(y.sum()),
                            coverage=float(g[y == 1].mean()), invocation=float(g.mean()), **mm))
    res['ch_test'] = rows_ch
    # 消融：负类仅 CH 良性 A —— 分别给"无门控 RF"和"带门控级联"两种口径
    ys, p_rf, p_cas, gs = [], [], [], []
    for tag in ['dos', 'fuzzy', 'gear', 'rpm']:
        c = caps[tag]; m = c['te'] & c['ne']
        X, yv = c['X'][m], c['y'][m]
        gg = gate(X)
        pr = (rf_A.predict_proba(X)[:, 1] > 0.5).astype(int)
        pc = np.zeros(len(X), int)
        if gg.any():
            pc[gg] = (rf_A.predict_proba(X[gg])[:, 1] > 0.5).astype(int)
        ys.append(yv); p_rf.append(pr); p_cas.append(pc); gs.append(gg)
    y = np.concatenate(ys); g = np.concatenate(gs)
    for name, pp in [('full_negA_only_rf', np.concatenate(p_rf)),
                     ('full_negA_only_gated', np.concatenate(p_cas))]:
        mm = metrics(y, pp); mm.pop('pos', None); mm.pop('neg', None)
        rows_ch.append(dict(featset=name, n=int(len(y)), pos=int(y.sum()),
                            coverage=float(g[y == 1].mean()), invocation=float(g.mean()), **mm))
    # 良性 B
    rows_b = []
    for name, (rf, cc) in rfs.items():
        p = (rf.predict_proba(XB[:, cc])[:, 1] > 0.5).astype(int)
        gb = gate(XB)
        rows_b.append(dict(featset=name, n=int(len(XB)), fp=int(p.sum()), fpr=float(p.mean()),
                           gate_rate=float(gb.mean())))
    pbr = (rf_A.predict_proba(XB)[:, 1] > 0.5).astype(int)
    gb = gate(XB); pbc = np.zeros(len(XB), int)
    if gb.any():
        pbc[gb] = (rf_A.predict_proba(XB[gb])[:, 1] > 0.5).astype(int)
    rows_b.append(dict(featset='full_negA_only_rf', n=int(len(XB)), fp=int(pbr.sum()), fpr=float(pbr.mean()),
                       gate_rate=float(gb.mean())))
    rows_b.append(dict(featset='full_negA_only_gated', n=int(len(XB)), fp=int(pbc.sum()), fpr=float(pbc.mean()),
                       gate_rate=float(gb.mean())))
    res['benign_B'] = rows_b
    # 跨库
    rows_ot = []
    for name, (rf, cc) in rfs.items():
        for tag in ['ot_dos', 'ot_fuzzy', 'ot_imp']:
            c = caps[tag]; X, y = c['X'], c['y']
            p = (rf.predict_proba(X[:, cc])[:, 1] > 0.5).astype(int)
            mm = metrics(y, p); mm.pop('pos', None); mm.pop('neg', None)
            rows_ot.append(dict(featset=name, capture=tag, **mm))
    res['ot_cross'] = rows_ot
    res['elapsed_s'] = round(time.time() - t0, 1)
    jdump(res, outpath('out', 'a3', 'a3_baselines.json'))
    print(pd.DataFrame(rows_ch).to_string(index=False))
    print(pd.DataFrame(rows_b).to_string(index=False))
    log('A3-DONE', LOGP)


if __name__ == '__main__':
    main()
