# -*- coding: utf-8 -*-
"""C4 任务A-4：迁移实验的索引级落盘（a4_cal_test_scores.npz / rf dumps / a4_manifest.json）

管线与 a4_transfer.py 逐行同源（不改口径），增加落盘：
- a4_cal_test_scores.npz：CH/OT 标定段与测试段的逐桶分数（源/目标模型各一套）与标签
- rf_ch.joblib / rf_ot.joblib
- a4_manifest.json：四个阈值（CH source/target、OT source/target、CH模型@OT标定、
  OT模型@CH标定）、先验 nom/pmt 规范化哈希、模型哈希、8 行结果与 a4_transfer.json 对照

验收（脚本内硬断言）：CH→OT target_calib = 阈值 0.6274、F1 0.779468、tp/fp/fn/tn = 205/0/116/260。

纪律：n_jobs=1；只读 E:\\SCI 与 out/a4（对照）；只写 out/c4_indices。
"""
import os, sys, json, time, gc, hashlib, platform, ctypes

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

from common_lean import WORKSPACE, CH, OT, F8, read_can, metrics, log  # noqa: E402
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
import sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import joblib  # noqa: E402

OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')
WIN = 1.0
CH_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')]
OT_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('impersonation.parquet', 'impersonation')]
A4_JSON = os.path.join(V5, 'out', 'a4', 'a4_transfer.json')
EXP = dict(threshold=0.6274, F1=0.779468, tp=205, fp=0, fn=116, tn=260)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def peak_mem_mib():
    class PMC(ctypes.Structure):
        _fields_ = [('cb', ctypes.c_ulong), ('PageFaultCount', ctypes.c_ulong),
                    ('PeakWorkingSetSize', ctypes.c_size_t), ('WorkingSetSize', ctypes.c_size_t),
                    ('QuotaPeakPagedPoolUsage', ctypes.c_size_t), ('QuotaPagedPoolUsage', ctypes.c_size_t),
                    ('QuotaPeakNonPagedPoolUsage', ctypes.c_size_t), ('QuotaNonPagedPoolUsage', ctypes.c_size_t),
                    ('PagefileUsage', ctypes.c_size_t), ('PeakPagefileUsage', ctypes.c_size_t)]
    pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    h = k32.GetCurrentProcess()
    try:
        fn = k32.K32GetProcessMemoryInfo
        fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
        fn.restype = ctypes.c_int
        if fn(h, ctypes.byref(pmc), pmc.cb):
            return pmc.PeakWorkingSetSize / (1024 * 1024)
    except (AttributeError, OSError):
        pass
    return None


# ---------- 以下两个函数自 a4_transfer.py 原样复制（勿改口径） ----------
def aggregate_features(df, ids, nom, pmt):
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
        nom=nom, pmt=pmt,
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
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} (c4_a4_indices) =====\n")
    log('C4-A4 迁移索引级落盘（管线=a4_transfer.py 同源）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} n_jobs=1', LOGP)

    ch = prep_corpus(CH, 'normal.parquet', CH_ATT)
    ot = prep_corpus(OT, 'attack_free.parquet', OT_ATT)
    log(f'  CH: ids={ch["n_ids"]} train={ch["n_tr"]} cal={ch["n_cal"]} test={ch["n_te"]}', LOGP)
    log(f'  OT: ids={ot["n_ids"]} train={ot["n_tr"]} cal={ot["n_cal"]} test={ot["n_te"]}', LOGP)
    ov = len(set(ch['ids']) & set(ot['ids']))
    log(f'  ID 重叠: {ov} / CH {ch["n_ids"]} / OT {ot["n_ids"]}', LOGP)

    rf_ch = fit_rf(ch['Xtr'], ch['ytr'])
    rf_ot = fit_rf(ot['Xtr'], ot['ytr'])
    s_ch_cal = rf_ch.predict_proba(ch['Xcal'])[:, 1]
    s_ot_cal = rf_ot.predict_proba(ot['Xcal'])[:, 1]
    t_ch = th(s_ch_cal, ch['ycal']); t_ot = th(s_ot_cal, ot['ycal'])
    t_ot_for_ch = th(rf_ch.predict_proba(ot['Xcal'])[:, 1], ot['ycal'])
    t_ch_for_ot = th(rf_ot.predict_proba(ch['Xcal'])[:, 1], ch['ycal'])
    log(f'  阈值: CH source/target={t_ch:.4f} OT source/target={t_ot:.4f} '
        f'CH模型@OT标定={t_ot_for_ch:.4f} OT模型@CH标定={t_ch_for_ot:.4f}', LOGP)

    # 分数落盘
    s_ot_by_ch = rf_ch.predict_proba(ot['Xte'])[:, 1]
    s_ch_by_ot = rf_ot.predict_proba(ch['Xte'])[:, 1]
    s_ch_te = rf_ch.predict_proba(ch['Xte'])[:, 1]
    s_ot_te = rf_ot.predict_proba(ot['Xte'])[:, 1]
    np.savez_compressed(os.path.join(OUTDIR, 'a4_cal_test_scores.npz'),
                        ch_cal_scores=s_ch_cal.astype(np.float64), ch_cal_labels=ch['ycal'].astype(np.int8),
                        ch_te_scores_rfch=s_ch_te, ch_te_labels=ch['yte'].astype(np.int8),
                        ch_te_scores_rfot=s_ch_by_ot,
                        ot_cal_scores=s_ot_cal.astype(np.float64), ot_cal_labels=ot['ycal'].astype(np.int8),
                        ot_te_scores_rfch=s_ot_by_ch, ot_te_scores_rfot=s_ot_te,
                        ot_te_labels=ot['yte'].astype(np.int8))
    joblib.dump(rf_ch, os.path.join(OUTDIR, 'rf_ch.joblib'))
    joblib.dump(rf_ot, os.path.join(OUTDIR, 'rf_ot.joblib'))

    def ev(tag, scores, y, thr):
        p = (scores > thr).astype(int)
        m = metrics(y, p); m.pop('pos', None); m.pop('neg', None)
        log(f'  [{tag:<26}] thr={thr:.4f} F1={m["F1"]} P={m["P"]} R={m["R"]} FPR={m["FPR"]}', LOGP)
        return dict(threshold=round(float(thr), 4), **m)

    rows = {
        'CH->CH|source_calib': ev('CH->CH source_calib', s_ch_te, ch['yte'], t_ch),
        'CH->CH|target_calib': ev('CH->CH target_calib', s_ch_te, ch['yte'], t_ch),
        'OT->OT|source_calib': ev('OT->OT source_calib', s_ot_te, ot['yte'], t_ot),
        'OT->OT|target_calib': ev('OT->OT target_calib', s_ot_te, ot['yte'], t_ot),
        'CH->OT|source_calib': ev('CH->OT source_calib', s_ot_by_ch, ot['yte'], t_ch),
        'CH->OT|target_calib': ev('CH->OT target_calib', s_ot_by_ch, ot['yte'], t_ot_for_ch),
        'OT->CH|source_calib': ev('OT->CH source_calib', s_ch_by_ot, ch['yte'], t_ot),
        'OT->CH|target_calib': ev('OT->CH target_calib', s_ch_by_ot, ch['yte'], t_ch_for_ot),
    }

    # 与 a4_transfer.json 八行逐一对照
    a4j = json.load(open(A4_JSON, encoding='utf-8'))
    diffs = {}
    for k, v in rows.items():
        r0 = a4j['rows'].get(k)
        if r0 is None:
            diffs[k] = 'missing in a4_transfer.json'
            continue
        d = {}
        for kk in ['threshold', 'F1', 'P', 'R', 'FPR', 'tp', 'fp', 'fn', 'tn']:
            if abs(float(v[kk]) - float(r0[kk])) > 1e-9:
                d[kk] = (v[kk], r0[kk])
        if d:
            diffs[k] = d
        else:
            log(f'  对照 {k}: EXACT', LOGP)
    for k, d in diffs.items():
        log(f'  对照 {k}: DIFF {d}', LOGP)

    # 验收：CH->OT|target_calib
    r = rows['CH->OT|target_calib']
    chk = (abs(r['threshold'] - EXP['threshold']) <= 5e-5 and abs(r['F1'] - EXP['F1']) <= 5e-6
           and r['tp'] == EXP['tp'] and r['fp'] == EXP['fp'] and r['fn'] == EXP['fn'] and r['tn'] == EXP['tn'])
    all_ok = bool(chk and not diffs)
    log(f'  验收 CH->OT target: thr={r["threshold"]} F1={r["F1"]} tp={r["tp"]} fp={r["fp"]} '
        f'fn={r["fn"]} tn={r["tn"]} {"PASS" if chk else "FAIL"}; 八行对照 {"EXACT" if not diffs else "DIFF"} '
        f'→ {"ALL PASS" if all_ok else "FAIL"}', LOGP)

    # 先验规范化哈希（方法与 c4_a1_indices 相同）
    def prior_sha(nom, pmt):
        nom_canon = json.dumps({str(int(k)): float(v) for k, v in sorted(nom.items(), key=lambda kv: int(kv[0]))},
                               sort_keys=True, ensure_ascii=True)
        pmt_canon = pmt.sort_index().to_csv(float_format='%.17g', lineterminator='\n')
        return (hashlib.sha256(nom_canon.encode('utf-8')).hexdigest(),
                hashlib.sha256(pmt_canon.encode('utf-8')).hexdigest())

    ch_nom_sha, ch_pmt_sha = prior_sha(ch['nom'], ch['pmt'])
    ot_nom_sha, ot_pmt_sha = prior_sha(ot['nom'], ot['pmt'])

    manifest = dict(
        task='C4-A4 迁移索引级落盘（任务单4 2026-11-11）',
        generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
        elapsed_s=round(time.time() - t0, 1), peak_working_set_mib=peak_mem_mib(),
        env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                 numpy=np.__version__, joblib=joblib.__version__, n_jobs=1,
                 machine=platform.node()),
        protocol=dict(benign_split='50/25/25 by time (a4 同)', attack_split='row halves',
                      prior='target-local benign train 段', calib='1e-3 quantile on benign calib'),
        id_overlap=int(ov),
        sizes=dict(ch={k: ch[k] for k in ['n_ids', 'n_tr', 'n_cal', 'n_te']},
                   ot={k: ot[k] for k in ['n_ids', 'n_tr', 'n_cal', 'n_te']}),
        thresholds=dict(ch_source_target=t_ch, ot_source_target=t_ot,
                        ch_model_on_ot_calib=t_ot_for_ch, ot_model_on_ch_calib=t_ch_for_ot),
        prior=dict(ch=dict(ids=int(ch['n_ids']), nom_sha256=ch_nom_sha, pmt_sha256=ch_pmt_sha),
                   ot=dict(ids=int(ot['n_ids']), nom_sha256=ot_nom_sha, pmt_sha256=ot_pmt_sha),
                   method='nom: json.dumps(sorted {id: median}); pmt: sort_index().to_csv(%.17g)'),
        rows=rows,
        acceptance=dict(ch_ot_target=rows['CH->OT|target_calib'], expected=EXP, passed=bool(chk)),
        compare_vs_a4_json={k: ('EXACT' if k not in diffs else diffs[k]) for k in rows},
        files=dict(scores_npz=sha256_file(os.path.join(OUTDIR, 'a4_cal_test_scores.npz')),
                   rf_ch_joblib=sha256_file(os.path.join(OUTDIR, 'rf_ch.joblib')),
                   rf_ot_joblib=sha256_file(os.path.join(OUTDIR, 'rf_ot.joblib'))))
    with open(os.path.join(OUTDIR, 'a4_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    log(f'C4-A4 DONE elapsed={time.time() - t0:.1f}s peak_mem={peak_mem_mib() or 0:.0f}MiB', LOGP)
    if not all_ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
