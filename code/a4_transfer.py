# -*- coding: utf-8 -*-
"""A4：跨库迁移的"时间分离 + 阈值策略"重做（E3）

与 legacy 的区别
- 良性切成 train 50% / calib 25% / test 25%（按时间），标定集与测试集**不重叠**
- 攻击帧前一半训练、后一半测试（同 legacy）
- 阈值两种：源库标定（source calib 99.9% 分位）/ 目标库标定（target calib 99.9% 分位）
- 先验始终由**目标库自己的良性训练段**学习（与正文一致）
- 另加"源先验"可行性检查：CH/OT 的 ID 重叠率
"""
import os, sys, json, time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import WORKSPACE, CH, OT, F8, outpath, read_can, metrics, jdump, log

sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids
from sklearn.ensemble import RandomForestClassifier

LOGP = outpath('out', 'a4', 'a4_run.log')
WIN = 1.0
CH_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')]
OT_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('impersonation.parquet', 'impersonation')]


def aggregate_features(df, ids, nom, pmt):
    """逐字复制 cross_dataset_v1.aggregate_features（8 维 ID 无关聚合特征）"""
    n = len(ids); idx = {i: k for k, i in enumerate(ids)}
    nom_arr = np.array([nom.get(i, np.inf) for i in ids], dtype=np.float64)
    b = (df.ts.values // WIN).astype(np.int64); T = int(b.max()) + 1
    isb = df.id.isin(idx).values
    d = df[isb]
    jd = d.id.map(idx).values.astype(np.int64)
    bj = (d.ts.values // WIN).astype(np.int64) * n + jd
    cnt = np.bincount(bj, minlength=T * n).reshape(T, n).astype(np.float32)
    ds = d.sort_values(['id', 'ts'])
    jd_ds = ds.id.map(idx).values.astype(np.int64)
    dts = ds.groupby('id')['ts'].diff().values
    m = ~np.isnan(dts)
    bj2 = (ds.ts.values[m] // WIN).astype(np.int64) * n + jd_ds[m]
    exp = dts[m] / np.maximum(nom_arr[jd_ds[m]], 1e-6)
    c2 = np.bincount(bj2, minlength=T * n).reshape(T, n).astype(np.float32)
    s1 = np.bincount(bj2, weights=exp, minlength=T * n).reshape(T, n)
    s2 = np.bincount(bj2, weights=exp * exp, minlength=T * n).reshape(T, n)
    imean = np.where(c2 > 0, s1 / np.maximum(c2, 1), 0)
    istd = np.where(c2 > 1, np.sqrt(np.maximum(s2 / np.maximum(c2, 1) - imean ** 2, 0)), 0)
    pay = d[F8].values.astype(np.float32)
    pmean = (np.bincount(bj, weights=pay.mean(axis=1), minlength=T * n).reshape(T, n) / np.maximum(cnt, 1))
    pmv = pmt.reindex(ds.id.values).fillna(0).values
    dev = np.abs(ds[F8].values.astype(np.float32) - pmv).mean(axis=1)
    pdev = (np.bincount((ds.ts.values // WIN).astype(np.int64) * n + jd_ds, weights=dev, minlength=T * n).reshape(T, n) / np.maximum(cnt, 1))
    exp_cnt = (WIN / np.maximum(nom_arr[None, :], 1e-6)).astype(np.float32)
    rate_dev = np.abs(cnt - exp_cnt) / np.maximum(exp_cnt, 1)
    novel_cnt = np.bincount((df.ts.values // WIN).astype(np.int64)[~isb], minlength=T).astype(np.float32) if (~isb).any() else np.zeros(T, np.float32)
    total = cnt.sum(axis=1) + novel_cnt
    novel_rate = novel_cnt / np.maximum(total, 1)
    exp_tot = exp_cnt.sum(axis=1)
    X = np.stack([
        total / np.maximum(exp_tot, 1e-6), novel_rate, novel_cnt / 100.0,
        np.where(c2.sum(axis=1) > 0, (imean * c2).sum(axis=1) / np.maximum(c2.sum(axis=1), 1), 0),
        np.where(c2.sum(axis=1) > 0, (istd * c2).sum(axis=1) / np.maximum(c2.sum(axis=1), 1), 0),
        istd.max(axis=1),
        np.where(cnt.sum(axis=1) > 0, (pdev * cnt).sum(axis=1) / np.maximum(cnt.sum(axis=1), 1), 0),
        pdev.max(axis=1)], axis=1).astype(np.float32)
    y = np.zeros(T, dtype=np.int8); np.maximum.at(y, b, df.label.values.astype(np.int8))
    return X, y, T


def prep_corpus(lib, normal_name, attacks):
    nrm = read_can(os.path.join(lib, normal_name)); nrm['ts'] -= nrm['ts'].min()
    q1, q2 = float(nrm.ts.quantile(0.5)), float(nrm.ts.quantile(0.75))
    ntr = nrm[nrm.ts <= q1]; ncal = nrm[(nrm.ts > q1) & (nrm.ts <= q2)]; nte = nrm[nrm.ts > q2]
    nom, pmt = build_nominal(ntr); ids = benign_ids(nom)

    def fe(df):
        """聚合特征 + 只保留非空桶（空桶会把 99.9% 分位拉到 0，必须剔除）"""
        X, y, T = aggregate_features(df, ids, nom, pmt)
        b = (df.ts.values // WIN).astype(np.int64)
        tot = np.bincount(b, minlength=T)
        m = tot[:len(X)] > 0
        return X[m], y[m], int(m.sum()), int((~m).sum())

    Xtr, ytr, ntr_ok, ntr_empty = fe(ntr)
    Xcal, ycal, ncal_ok, ncal_empty = fe(ncal)
    Xte, yte, nte_ok, nte_empty = fe(nte)
    parts_tr, parts_te = [(Xtr, ytr)], [(Xte, yte)]
    for fn, src in attacks:
        d = read_can(os.path.join(lib, fn)); d['ts'] -= d['ts'].min()
        a = d[d.label == 1]; h = len(a) // 2
        X1, y1, _, _ = fe(a.iloc[:h])
        X2, y2, _, _ = fe(a.iloc[h:])
        parts_tr.append((X1, y1)); parts_te.append((X2, y2))
        del d, a
    return dict(
        ids=ids, n_ids=len(ids),
        Xtr=np.vstack([p[0] for p in parts_tr]), ytr=np.concatenate([p[1] for p in parts_tr]),
        Xcal=Xcal, ycal=ycal, Xte=np.vstack([p[0] for p in parts_te]),
        yte=np.concatenate([p[1] for p in parts_te]),
        cal_span=float(ncal.ts.max() - ncal.ts.min()), test_span=float(nte.ts.max() - nte.ts.min()),
        n_cal=ncal_ok, n_tr=int(len(np.concatenate([p[1] for p in parts_tr]))),
        n_te=int(len(np.concatenate([p[1] for p in parts_te]))),
        empty=dict(train=ntr_empty, cal=ncal_empty, test=nte_empty),
    )


def fit_rf(X, y, seed=0):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    r = np.random.default_rng(seed)
    sel = np.concatenate([pos, r.choice(neg, min(len(neg), len(pos)), replace=False)])
    r.shuffle(sel)
    return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X[sel], y[sel])


def th(scores, y, cap=1e-3):
    b = scores[y == 0]
    return float(np.quantile(b, 1 - cap)) if len(b) else 0.5


def main():
    t0 = time.time()
    log('A4 迁移：时间分离 + 阈值策略', LOGP)
    ch = prep_corpus(CH, 'normal.parquet', CH_ATT)
    ot = prep_corpus(OT, 'attack_free.parquet', OT_ATT)
    log(f'  CH: ids={ch["n_ids"]} train={ch["n_tr"]} cal={ch["n_cal"]}({ch["cal_span"]:.0f}s) test={ch["n_te"]}', LOGP)
    log(f'  OT: ids={ot["n_ids"]} train={ot["n_tr"]} cal={ot["n_cal"]}({ot["cal_span"]:.0f}s) test={ot["n_te"]}', LOGP)
    ov = len(set(ch['ids']) & set(ot['ids']))
    log(f'  ID 重叠: {ov} / CH {ch["n_ids"]} / OT {ot["n_ids"]}', LOGP)

    rf_ch = fit_rf(ch['Xtr'], ch['ytr'])
    rf_ot = fit_rf(ot['Xtr'], ot['ytr'])
    s_ch_cal = rf_ch.predict_proba(ch['Xcal'])[:, 1]
    s_ot_cal = rf_ot.predict_proba(ot['Xcal'])[:, 1]
    t_ch = th(s_ch_cal, ch['ycal']); t_ot = th(s_ot_cal, ot['ycal'])
    log(f'  源库标定阈值: CH={t_ch:.4f} OT={t_ot:.4f}', LOGP)

    def ev(tag, scores, y, thr):
        p = (scores > thr).astype(int)
        m = metrics(y, p); m.pop('pos', None); m.pop('neg', None)
        log(f'  [{tag:<26}] thr={thr:.3f} F1={m["F1"]:.4f} P={m["P"]:.3f} R={m["R"]:.3f} FPR={m["FPR"]} '
            f'pos={m["tp"]+m["fn"]}/neg={m["tn"]+m["fp"]}', LOGP)
        return dict(threshold=round(float(thr), 4), **m)

    res = {'protocol': dict(benign_split='50/25/25 by time', attack_split='row halves',
                            prior='target-local benign train段', calib=f'{1e-3:.3f} quantile on benign calib'),
           'id_overlap': ov, 'sizes': {k: v for k, v in ch.items() if k.startswith('n_')},
           'rows': {}}
    R = res['rows']
    # 目标阈值：一律取自"目标库自己的标定段"（与测试段不重叠），不得用测试池
    t_ch_target = th(rf_ch.predict_proba(ch['Xcal'])[:, 1], ch['ycal'])   # == t_ch（同库）
    t_ot_target = th(rf_ot.predict_proba(ot['Xcal'])[:, 1], ot['ycal'])   # == t_ot（同库）
    t_ot_for_ch = th(rf_ch.predict_proba(ot['Xcal'])[:, 1], ot['ycal'])   # CH 模型在 OT 标定段上的分位
    t_ch_for_ot = th(rf_ot.predict_proba(ch['Xcal'])[:, 1], ch['ycal'])   # OT 模型在 CH 标定段上的分位
    log(f'  目标标定阈值: CH自={t_ch_target:.4f} OT自={t_ot_target:.4f} '
        f'CH模型@OT标定={t_ot_for_ch:.4f} OT模型@CH标定={t_ch_for_ot:.4f}', LOGP)
    res['target_thresholds'] = dict(ch_self=t_ch_target, ot_self=t_ot_target,
                                    ch_model_on_ot_calib=t_ot_for_ch, ot_model_on_ch_calib=t_ch_for_ot)
    # 源内（同一套切分）
    R['CH->CH|source_calib'] = ev('CH->CH source_calib', rf_ch.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ch)
    R['CH->CH|target_calib'] = ev('CH->CH target_calib', rf_ch.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ch_target)
    R['OT->OT|source_calib'] = ev('OT->OT source_calib', rf_ot.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ot)
    R['OT->OT|target_calib'] = ev('OT->OT target_calib', rf_ot.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ot_target)
    # 跨库：目标先验 + 源/目标阈值
    s_ot_by_ch = rf_ch.predict_proba(ot['Xte'])[:, 1]
    R['CH->OT|source_calib'] = ev('CH->OT source_calib', s_ot_by_ch, ot['yte'], t_ch)
    R['CH->OT|target_calib'] = ev('CH->OT target_calib', s_ot_by_ch, ot['yte'], t_ot_for_ch)
    s_ch_by_ot = rf_ot.predict_proba(ch['Xte'])[:, 1]
    R['OT->CH|source_calib'] = ev('OT->CH source_calib', s_ch_by_ot, ch['yte'], t_ot)
    R['OT->CH|target_calib'] = ev('OT->CH target_calib', s_ch_by_ot, ch['yte'], t_ch_for_ot)
    res['elapsed_s'] = round(time.time() - t0, 1)
    jdump(res, outpath('out', 'a4', 'a4_transfer.json'))
    log('A4-DONE', LOGP)


if __name__ == '__main__':
    main()
