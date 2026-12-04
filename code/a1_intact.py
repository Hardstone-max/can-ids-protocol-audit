# -*- coding: utf-8 -*-
"""A1：级联的真实混合流重评（替代 legacy 的"筛攻击帧 + 空桶"总体）

协议要点
- 每个 capture 用**完整流**（正常帧 + 攻击帧）按 1 s 切桶；空桶单列并排除出主指标
- 训练/测试按攻击帧时间中位数切分，并丢弃跨切点的桶（purge）
- 标签：any-frame（主）与 majority>50%（辅）
- 门控阈值仍只由 CH 良性训练半标定（与 legacy 同）
- 对照：gate-only、gate+RF（legacy 训练）、gate+RF（混合流训练）、RF-only（无门控）
- OTIDS 三个 capture 作为跨库测试，不参与训练
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import (WORKSPACE, CH, OT, F8, outpath, read_can, metrics, confusion, jdump, log)

sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features
from sklearn.ensemble import RandomForestClassifier

LOGP = outpath('out', 'a1', 'a1_run.log')
WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
OT_ATT = [('dos', 'ot_dos'), ('fuzzy', 'ot_fuzzy'), ('impersonation', 'ot_imp')]


def stream(path):
    d = read_can(path)
    d = d.sort_values('ts', kind='mergesort').reset_index(drop=True)
    d['ts'] -= d['ts'].min()
    return d


def bucket_labels(d):
    b = (d.ts.values // WIN).astype(np.int64)
    T = int(b.max()) + 1
    tot = np.bincount(b, minlength=T)
    att = np.bincount(b[d.label.values == 1], minlength=T)
    nonempty = tot > 0
    y_any = (att > 0) & nonempty
    y_maj = (att * 2 > tot) & nonempty
    return b, T, tot, att, nonempty, y_any, y_maj


def fit_rf(X, y, seed=0, neg_ratio=2.0):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    r = np.random.default_rng(seed)
    n_neg = min(len(neg), int(neg_ratio * len(pos)) if len(pos) else len(neg))
    sel = np.concatenate([pos, r.choice(neg, n_neg, replace=False)])
    return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X[sel], y[sel]), len(sel), len(pos), n_neg


def main():
    t0 = time.time()
    log('A1 真实混合流级联重评', LOGP)

    # ---------- 良性训练半 + 先验 ----------
    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    cut = float(nrm.ts.quantile(0.5))
    nA = nrm[nrm.ts <= cut].reset_index(drop=True)
    nB = nrm[nrm.ts > cut].reset_index(drop=True)
    del nrm
    nom, pmt = build_nominal(nA)
    ids = benign_ids(nom); n = len(ids)
    XnA, _, _ = segment_features(nA, ids, nom, pmt, 'normal')
    XnB, _, _ = segment_features(nB, ids, nom, pmt, 'normal')
    _bB = (nB.ts.values // WIN).astype(np.int64)
    _totB = np.bincount(_bB, minlength=len(XnB))
    neB = _totB > 0
    cnt_cols = list(range(n)); rep_cols = [5 * n + i for i in range(n)]; nov_col = n * 7 + 1
    q = np.quantile(XnA[:, cnt_cols], 0.999, axis=0)
    th_cnt = np.maximum(q, q + 1)
    th_rep = np.maximum(np.quantile(np.nan_to_num(XnA[:, rep_cols]), 0.999, axis=0), 0.5)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), 0.999)), 1e-6)
    log(f'  先验 IDs={n} 良性训练桶={len(XnA)} 测试桶={len(XnB)} nov={th_nov:.2e}', LOGP)

    def gate(X, use_rep):
        t = (np.nan_to_num(X[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) | \
            (np.nan_to_num(X[:, nov_col]) > th_nov)
        if use_rep:
            t = t | (np.nan_to_num(X[:, rep_cols]) > th_rep[None, :]).any(axis=1)
        return t

    # ---------- legacy 训练（筛攻击帧，仅 CH） ----------
    Xl, yl = [], []
    Xl.append(XnA); yl.append(np.zeros(len(XnA), np.int8))
    for fn, _ in CH_ATT:
        d = stream(os.path.join(CH, fn + '.parquet'))
        a = d[d.label == 1]
        h = len(a) // 2
        X, y, _ = segment_features(a.iloc[:h].copy(), ids, nom, pmt, fn)
        Xl.append(X); yl.append(y)
        del d, a
    rf_legacy, n_sel, n_pos, n_neg = fit_rf(np.vstack(Xl), np.concatenate(yl))
    log(f'  legacy RF: 训练桶={n_sel} (pos={n_pos}, neg={n_neg})', LOGP)

    # ---------- 混合流：逐 capture 提特征、切分 ----------
    caps = {}
    for fn, tag in CH_ATT:
        d = stream(os.path.join(CH, fn + '.parquet'))
        b, T, tot, att, nonempty, y_any, y_maj = bucket_labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn)
        at = d.ts.values[d.label.values == 1]
        cut_t = float(np.median(at))
        cut_b = int(cut_t // WIN)
        bk = np.arange(T)
        tr = bk < cut_b          # 桶级训练掩码（不含跨切点桶）
        te = bk > cut_b          # 桶级测试掩码
        caps[tag] = dict(X=X, y_any=y_any, y_maj=y_maj, nonempty=nonempty,
                         train_mask=tr, test_mask=te, tot=tot, att=att, T=T,
                         cut=cut_t, src='CH', fn=fn)
        log(f'  CH/{fn}: T={T} 非空={nonempty.sum()} 训练桶={int((tr & nonempty).sum())} '
            f'测试桶={int((te & nonempty).sum())} 切点={cut_t:.1f}s 丢弃桶={cut_b}', LOGP)
        del d
    for fn, tag in OT_ATT:
        d = stream(os.path.join(OT, fn + '.parquet'))
        b, T, tot, att, nonempty, y_any, y_maj = bucket_labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn)
        caps[tag] = dict(X=X, y_any=y_any, y_maj=y_maj, nonempty=nonempty,
                         train_mask=np.zeros(len(y_any), bool),
                         test_mask=np.ones(len(y_any), bool), tot=tot, att=att, T=T,
                         cut=None, src='OT', fn=fn)
        log(f'  OT/{fn}: T={T} 非空={nonempty.sum()} (跨库测试，不参与训练)', LOGP)
        del d

    # ---------- 混合流训练（仅 CH 训练半 + 良性 A） ----------
    Xc, yc = [XnA], [np.zeros(len(XnA), np.int8)]
    for tag in [t for _, t in CH_ATT]:
        c = caps[tag]
        m = c['train_mask'] & c['nonempty']
        Xc.append(c['X'][m]); yc.append(c['y_any'][m].astype(np.int8))
    rf_intact, n_sel2, n_pos2, n_neg2 = fit_rf(np.vstack(Xc), np.concatenate(yc))
    log(f'  混合流 RF: 训练桶={n_sel2} (pos={n_pos2}, neg={n_neg2})', LOGP)
    del Xc, yc

    # ---------- 评估 ----------
    def evalset(X, y, nonempty, mask, use_rep, rf, mode):
        m = mask & nonempty
        Xm, ym = X[m], y[m]
        g = gate(Xm, use_rep)
        if mode == 'gate_only':
            pred = g.astype(int)
        elif mode == 'rf_only':
            pred = (rf.predict_proba(Xm)[:, 1] > 0.5).astype(int)  # 无门控，g 仅用于报告 coverage
        else:  # cascade
            pred = np.zeros(len(Xm), int)
            if g.any():
                pred[g] = (rf.predict_proba(Xm[g])[:, 1] > 0.5).astype(int)
        mm = metrics(ym, pred)
        mm.pop('pos', None); mm.pop('neg', None)
        return dict(n=int(len(ym)), pos=int(ym.sum()), neg=int((ym == 0).sum()),
                    coverage=float(g[ym == 1].mean()) if (ym == 1).any() else None,
                    gate_rate_benign=float(g[ym == 0].mean()) if (ym == 0).any() else None,
                    invocation=float(g.mean()), **mm)

    variants = [('legacy_rf', rf_legacy), ('intact_rf', rf_intact)]
    out = {'meta': dict(prior_ids=n, benign_train_buckets=int(len(XnA)),
                        benign_test_buckets=int(len(XnB)),
                        thresholds=dict(novel=th_nov, cnt_med=float(np.median(th_cnt)),
                                        rep_med=float(np.median(th_rep)))),
           'results': {}}

    # 良性-only 参照：CH normal 测试半
    for vname, rf in variants:
        for gate_name, use_rep in [('T', False), ('T+rep', True)]:
            for mode in ['cascade', 'gate_only', 'rf_only']:
                r = evalset(XnB, np.zeros(len(XnB), np.int8), neB,
                            neB, use_rep, rf, mode)
                # 良性集没有正类，coverage 置空
                r['coverage'] = None
                out['results'].setdefault(f'{vname}|{gate_name}|{mode}', {})['ch_normal_B'] = r
                log(f'  [{vname}|{gate_name}|{mode}] ch_normal_B n={r["n"]} inv={r["invocation"]:.4f} '
                    f'FPR={r["FPR"]} FP={r["fp"]}', LOGP)

    for tag, c in caps.items():
        for vname, rf in variants:
            for gate_name, use_rep in [('T', False), ('T+rep', True)]:
                for mode in ['cascade', 'gate_only', 'rf_only']:
                    for lname, y in [('any', c['y_any']), ('maj', c['y_maj'])]:
                        r = evalset(c['X'], y, c['nonempty'], c['test_mask'], use_rep, rf, mode)
                        key = f'{vname}|{gate_name}|{mode}|{lname}'
                        out['results'].setdefault(key, {})[tag] = r
        log(f'  {tag} 评估完成', LOGP)

    out['elapsed_s'] = round(time.time() - t0, 1)
    jdump(out, outpath('out', 'a1', 'a1_intact.json'))

    # ---------- 扁平表 ----------
    rows = []
    for key, per in out['results'].items():
        parts = key.split('|')
        v = parts[0]; gname = parts[1]; mode = parts[2]
        lname = parts[3] if len(parts) > 3 else 'any'
        for cap, r in per.items():
            rows.append(dict(protocol=v, gate=gname, mode=mode, label=lname, capture=cap, **r))
    df = pd.DataFrame(rows)
    csv = outpath('out', 'a1', 'a1_table.csv')
    df.to_csv(csv, index=False, encoding='utf-8-sig')
    log(f'  表: {csv}  ({len(df)} 行)', LOGP)
    log('A1-DONE', LOGP)


if __name__ == '__main__':
    main()
