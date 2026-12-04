# -*- coding: utf-8 -*-
"""A0：旧结果复现（不改旧脚本、不改旧数据）

A0.1  CNN v4 指标：用已存 scores/labels 复算 seed-0 的 F1/FPR/混淆矩阵
A0.2  级联（two_stage_v2）：用 prior_features 原函数、同顺序同随机源重算，
      仅改内存管理（逐流加载、测试特征只提一次），与保存日志逐项比对
"""
import os, sys, json, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import (WORKSPACE, CH, OT, F8, outpath, read_can, metrics, jdump, log)

sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features
from sklearn.ensemble import RandomForestClassifier

LOGP = outpath('out', 'a0', 'a0_run.log')
RES = {}


def a01_cnn():
    log('A0.1 CNN v4 指标复算（archive scores）', LOGP)
    s = np.load(os.path.join(WORKSPACE, 'cnn_v4_scores.npy'))
    y = np.load(os.path.join(WORKSPACE, 'cnn_v4_labels.npy'))
    h = float(np.load(os.path.join(WORKSPACE, 'cnn_v4_h.npy'))[0])
    si = np.load(os.path.join(WORKSPACE, 'cnn_v4_int8_scores.npy'))
    m = metrics(y, (s > h).astype(int))
    # INT8 阈值未单独存档，本轮只记录分数范围与"用 float 阈值时的一致性"，
    # 正确层对齐的重算放到 A2。
    agree = float(((s > h).astype(int) == (si > h).astype(int)).mean())
    RES['cnn'] = dict(threshold=h, n=int(len(y)), float=m,
                      int8_score_min=float(si.min()), int8_score_max=float(si.max()),
                      agree_with_float_threshold=round(agree, 6))
    log(f'  n={len(y)} pos={int(y.sum())} float F1={m["F1"]} FPR={m["FPR"]} '
        f'TP={m["tp"]} FP={m["fp"]} FN={m["fn"]} TN={m["tn"]} h={h}', LOGP)
    log(f'  int8 score range [{si.min():.6f},{si.max():.6f}], '
        f'agreement@float-h={agree:.4%}', LOGP)


def build_parts():
    """按 two_stage_v2.py 的原顺序构造训练/测试流。"""
    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    cut = float(nrm.ts.quantile(0.5))
    nA = nrm[nrm.ts <= cut].copy()
    nB = nrm[nrm.ts > cut].copy()
    del nrm
    nom, pmt = build_nominal(nA)
    ids = benign_ids(nom)
    log(f'  先验：IDs={len(ids)}  训练良性格={len(nA):,}  测试良性格={len(nB):,}', LOGP)
    return nA, nB, nom, pmt, ids


def a02_cascade():
    t0 = time.time()
    log('A0.2 级联复算（two_stage_v2 同协议）', LOGP)
    nA, nB, nom, pmt, ids = build_parts()
    n = len(ids)

    # ---- 阶段2 训练 ----
    Xtr_l, ytr_l = [], []
    X, y, _ = segment_features(nA, ids, nom, pmt, 'normal')
    Xtr_l.append(X); ytr_l.append(y)
    for fn, src in [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'),
                    ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')]:
        d = read_can(os.path.join(CH, fn))
        d['ts'] -= d['ts'].min()
        a = d[d.label == 1]
        h = len(a) // 2
        s = a.iloc[:h].copy(); s['source'] = src
        del d, a
        X, y, _ = segment_features(s, ids, nom, pmt, src)
        Xtr_l.append(X); ytr_l.append(y)
        del s
    Xtr = np.vstack(Xtr_l); ytr = np.concatenate(ytr_l)
    del Xtr_l, ytr_l
    pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
    r = np.random.default_rng(0)
    sel = np.concatenate([pos, r.choice(neg, min(len(neg), len(pos) * 2), replace=False)])
    rf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr[sel], ytr[sel])
    log(f'  阶段2训练窗={len(sel)} pos={len(pos)} neg_total={len(neg)}', LOGP)

    # ---- 阶段1 阈值（良性 nA 校准）----
    XnA, _, _ = segment_features(nA, ids, nom, pmt, 'normal')
    cnt_cols = list(range(n))
    rep_cols = [5 * n + i for i in range(n)]
    nov_col = n * 7 + 1
    cnt_A = XnA[:, cnt_cols]
    q = np.quantile(cnt_A, 0.999, axis=0)
    th_cnt = np.maximum(q, q + 1)
    rep_A = np.nan_to_num(XnA[:, rep_cols])
    th_rep = np.maximum(np.quantile(rep_A, 0.999, axis=0), 0.5)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), 0.999)), 1e-6)
    log(f'  阶段1阈值: cnt中位={np.median(th_cnt):.1f} rep中位={np.median(th_rep):.1f} '
        f'nov={th_nov:.6f}', LOGP)

    def gate(X, use_rep):
        cnt = np.nan_to_num(X[:, cnt_cols])
        t = (cnt > th_cnt[None, :]).any(axis=1) | (np.nan_to_num(X[:, nov_col]) > th_nov)
        c = (np.nan_to_num(X[:, rep_cols]) > th_rep[None, :]).any(axis=1) if use_rep else np.zeros(len(X), bool)
        return t | c

    # ---- 测试流：一次提特征，两套门控复用 ----
    parts = []
    X, y, _ = segment_features(nB, ids, nom, pmt, 'normal')
    parts.append(dict(tag='normal', X=X, y=y))
    for fn, src in [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'),
                    ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')]:
        d = read_can(os.path.join(CH, fn)); d['ts'] -= d['ts'].min()
        a = d[d.label == 1]; h = len(a) // 2
        s = a.iloc[h:].copy(); s['source'] = src
        del d, a
        X, y, _ = segment_features(s, ids, nom, pmt, src)
        parts.append(dict(tag=src, X=X, y=y))
        del s
    imp = read_can(os.path.join(OT, 'impersonation.parquet'))
    impA = imp[imp.label == 1]; h2 = len(impA) // 2
    impB = impA.iloc[h2:].copy()
    del imp, impA
    X, y, _ = segment_features(impB, ids, nom, pmt, 'impersonation_unknown')
    parts.append(dict(tag='impersonation_unknown', X=X, y=y))
    del impB

    out = {'parts': {}, 'train': dict(n_sel=int(len(sel)), n_pos=int(len(pos)), n_neg=int(len(neg))),
           'thresholds': dict(cnt_med=float(np.median(th_cnt)), rep_med=float(np.median(th_rep)),
                              novel=float(th_nov))}
    for mode, use_rep in [('T', False), ('T+rep', True)]:
        all_y, all_p, n_total, n_stage2 = [], [], 0, 0
        for pt in parts:
            X, y = pt['X'], pt['y']
            fl = gate(X, use_rep)
            n_total += len(X); n_stage2 += int(fl.sum())
            pred = np.zeros(len(X), int)
            if fl.any():
                pred[fl] = (rf.predict_proba(X[fl])[:, 1] > 0.5).astype(int)
            all_y.append(y); all_p.append(pred)
            cov = float(fl[y == 1].mean()) if (y == 1).any() else None
            d = dict(n=len(y), pos=int(y.sum()), neg=int((y == 0).sum()),
                     gate_trig=int(fl.sum()), coverage=cov,
                     final_fp=int(((y == 0) & (pred == 1)).sum()),
                     metrics=metrics(y, pred))
            out['parts'].setdefault(mode, {})[pt['tag']] = d
            log(f'  [{mode}] {pt["tag"]:<22} n={len(y):<5} neg={d["neg"]:<5} '
                f'gate={d["gate_trig"]:<5} cov={cov if cov is None else round(cov,3)} '
                f'F1={d["metrics"]["F1"]:.4f} FP={d["final_fp"]}', LOGP)
        y_all = np.concatenate(all_y); p_all = np.concatenate(all_p)
        agg = metrics(y_all, p_all)
        agg['call_rate'] = n_stage2 / n_total
        agg['n_evaluated'] = n_total; agg['n_triggered'] = n_stage2
        out[mode] = agg
        log(f'  == [{mode}] 汇总 F1={agg["F1"]:.4f} FPR={agg["FPR"]} '
            f'调用率={agg["call_rate"]*100:.2f}% ({n_stage2}/{n_total}) '
            f'TP={agg["tp"]} FP={agg["fp"]} FN={agg["fn"]} TN={agg["tn"]}', LOGP)

    out['elapsed_s'] = round(time.time() - t0, 1)
    RES['cascade'] = out
    jdump(out, outpath('out', 'a0', 'cascade_repro.json'))
    log(f'  完成，用时 {out["elapsed_s"]}s', LOGP)


if __name__ == '__main__':
    a01_cnn()
    a02_cascade()
    jdump(RES, outpath('out', 'a0', 'a0_summary.json'))
    log('A0-DONE', LOGP)
