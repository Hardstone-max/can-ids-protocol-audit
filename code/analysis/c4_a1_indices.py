# -*- coding: utf-8 -*-
"""C4 任务A-1：intact 级联的索引级落盘（a1_buckets.npz / a1_model.joblib / a1_manifest.json）

管线与 a1_intact.py 逐行同源（= c1/c2 复用的同款），不改口径，只增加落盘：
- 每 capture 测试半区（非空桶）：bucket_index(0..T-1)、y_any、y_maj、gate(T, q=0.999)、
  pred_cascade、pred_rf_only → a1_buckets.npz
- rf_intact（200 树 seed 0 n_jobs=1）→ a1_model.joblib
- 训练池行号 sel（fit_rf 的 pos+下采样行索引，4403 行）、逐 capture 切点 cut_t/丢弃桶 cut_b、
  先验 nom/pmt 的规范化序列化与其 SHA256、模型 SHA256、阈值指纹 → a1_manifest.json

验收（脚本内硬断言，任一失败 exit 2）：
- pooled cascade tp/fp/fn/tn = 3205 / 0 / 19 / 3253
- pooled gate-only tp/fp/fn/tn = 3219 / 0 / 5 / 3253
- majority 正类桶（y_maj==1，测试半区非空）= 546

纪律：n_jobs=1；只读 E:\\SCI 与 out/a1（对照）；只写 out/c4_indices。
"""
import os, sys, json, time, gc, hashlib, platform, ctypes

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

from common_lean import (WORKSPACE, CH, read_can, confusion, log)  # noqa: E402
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
import sklearn  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import joblib  # noqa: E402

OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')
WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
Q = 0.999
EXP_CASCADE = dict(tp=3205, fp=0, fn=19, tn=3253)
EXP_GATEONLY = dict(tp=3219, fp=0, fn=5, tn=3253)
EXP_MAJ_POS = 546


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
    model = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X[sel], y[sel])
    return model, sel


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


def main():
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} (c4_a1_indices) =====\n")
    log('C4-A1 intact 级联索引级落盘（口径=a1_intact.py 同源）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} '
        f'numpy={np.__version__} joblib={joblib.__version__} n_jobs=1', LOGP)

    # ---------- 良性训练半 + 先验（同 a1） ----------
    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    cut = float(nrm.ts.quantile(0.5))
    nA = nrm[nrm.ts <= cut].reset_index(drop=True)
    nB = nrm[nrm.ts > cut].reset_index(drop=True)
    del nrm; gc.collect()
    nom, pmt = build_nominal(nA)
    ids = benign_ids(nom); n = len(ids)
    XnA, _, _ = segment_features(nA, ids, nom, pmt, 'normal')
    XnB, _, _ = segment_features(nB, ids, nom, pmt, 'normal')
    cnt_cols = list(range(n)); rep_cols = [5 * n + i for i in range(n)]; nov_col = n * 7 + 1
    log(f'  先验 IDs={n} nA={len(XnA)} nB={len(XnB)}', LOGP)

    # ---------- 逐 capture（同 a1 顺序） ----------
    caps = {}
    cap_meta = {}
    for fn_, tag in CH_ATT:
        t1 = time.time()
        d = stream(os.path.join(CH, fn_ + '.parquet'))
        b, T, tot, att, nonempty, y_any, y_maj = bucket_labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn_)
        at = d.ts.values[d.label.values == 1]
        cut_t = float(np.median(at)); cut_b = int(cut_t // WIN)
        bk = np.arange(T)
        caps[tag] = dict(X=X, y_any=y_any, y_maj=y_maj, nonempty=nonempty,
                         train_mask=bk < cut_b, test_mask=bk > cut_b,
                         bucket_index=bk)
        cap_meta[tag] = dict(T=int(T), nonempty=int(nonempty.sum()),
                             train=int(((bk < cut_b) & nonempty).sum()),
                             test=int(((bk > cut_b) & nonempty).sum()),
                             cut_t=round(cut_t, 6), cut_b=cut_b)
        log(f'  CH/{fn_}: T={T} 非空={int(nonempty.sum())} 训练={cap_meta[tag]["train"]} '
            f'测试={cap_meta[tag]["test"]} cut_t={cut_t:.3f}s cut_b={cut_b} 用时={time.time() - t1:.1f}s', LOGP)
        del d; gc.collect()

    # ---------- rf_intact（同 a1；记录 sel） ----------
    Xc, yc = [XnA], [np.zeros(len(XnA), np.int8)]
    for tag in CAPS:
        c = caps[tag]; m = c['train_mask'] & c['nonempty']
        Xc.append(c['X'][m]); yc.append(c['y_any'][m].astype(np.int8))
    Xtr_all = np.vstack(Xc); ytr_all = np.concatenate(yc)
    del Xc, yc; gc.collect()
    t1 = time.time()
    rf_intact, sel = fit_rf(Xtr_all, ytr_all)
    log(f'  rf_intact: 训练桶={len(sel)} (pos={int(ytr_all[sel].sum())}, neg={int((ytr_all[sel] == 0).sum())}) '
        f'用时={time.time() - t1:.1f}s', LOGP)

    # ---------- 阈值（同 a1 q=0.999） ----------
    qc = np.quantile(XnA[:, cnt_cols], Q, axis=0)
    th_cnt = np.maximum(qc, qc + 1)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), Q)), 1e-6)
    log(f'  阈值指纹: novel={th_nov:.6e} cnt_med={float(np.median(th_cnt))}', LOGP)

    def gate(X):
        return (np.nan_to_num(X[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) | \
               (np.nan_to_num(X[:, nov_col]) > th_nov)

    # ---------- 逐桶预测 + 落盘 ----------
    arrays = {}
    pooled = dict(cascade=dict(tp=0, fp=0, fn=0, tn=0), gate_only=dict(tp=0, fp=0, fn=0, tn=0))
    maj_pos = 0
    for tag in CAPS:
        c = caps[tag]
        m = c['test_mask'] & c['nonempty']
        Xm, ya, ym_ = c['X'][m], c['y_any'][m], c['y_maj'][m]
        g = gate(Xm)
        pred_casc = np.zeros(len(ya), np.int8)
        if g.any():
            pred_casc[g] = (rf_intact.predict_proba(Xm[g])[:, 1] > 0.5).astype(np.int8)
        pred_rf = (rf_intact.predict_proba(Xm)[:, 1] > 0.5).astype(np.int8)
        arrays[f'{tag}_bucket_index'] = c['bucket_index'][m].astype(np.int64)
        arrays[f'{tag}_y_any'] = ya.astype(np.int8)
        arrays[f'{tag}_y_maj'] = ym_.astype(np.int8)
        arrays[f'{tag}_gate'] = g.astype(np.int8)
        arrays[f'{tag}_pred_cascade'] = pred_casc
        arrays[f'{tag}_pred_rf_only'] = pred_rf
        cm_c = confusion(ya, pred_casc)
        cm_g = confusion(ya, g.astype(int))
        for k in ['tp', 'fp', 'fn', 'tn']:
            pooled['cascade'][k] += cm_c[k]
            pooled['gate_only'][k] += cm_g[k]
        mp = int(ym_.sum()); maj_pos += mp
        log(f'  {tag}: n={len(ya)} maj_pos={mp} | cascade tp={cm_c["tp"]} fp={cm_c["fp"]} '
            f'fn={cm_c["fn"]} tn={cm_c["tn"]}', LOGP)

    np.savez_compressed(os.path.join(OUTDIR, 'a1_buckets.npz'),
                        capture_names=np.array(CAPS), **arrays)
    joblib.dump(rf_intact, os.path.join(OUTDIR, 'a1_model.joblib'))
    model_sha = sha256_file(os.path.join(OUTDIR, 'a1_model.joblib'))
    npz_sha = sha256_file(os.path.join(OUTDIR, 'a1_buckets.npz'))

    # ---------- 验收 ----------
    chk_c = all(pooled['cascade'][k] == EXP_CASCADE[k] for k in EXP_CASCADE)
    chk_g = all(pooled['gate_only'][k] == EXP_GATEONLY[k] for k in EXP_GATEONLY)
    chk_m = maj_pos == EXP_MAJ_POS
    all_ok = bool(chk_c and chk_g and chk_m)
    log(f'  验收: cascade {pooled["cascade"]} (期望 3205/0/19/3253) {"PASS" if chk_c else "FAIL"}; '
        f'gate_only {pooled["gate_only"]} (期望 3219/0/5/3253) {"PASS" if chk_g else "FAIL"}; '
        f'maj_pos={maj_pos} (期望 546) {"PASS" if chk_m else "FAIL"} → {"ALL PASS" if all_ok else "FAIL"}', LOGP)

    # ---------- 先验序列化哈希 ----------
    nom_canon = json.dumps({str(int(k)): float(v) for k, v in sorted(nom.items(), key=lambda kv: int(kv[0]))},
                           sort_keys=True, ensure_ascii=True)
    pmt_canon = pmt.sort_index().to_csv(float_format='%.17g', lineterminator='\n')
    nom_sha = hashlib.sha256(nom_canon.encode('utf-8')).hexdigest()
    pmt_sha = hashlib.sha256(pmt_canon.encode('utf-8')).hexdigest()

    manifest = dict(
        task='C4-A1 intact 级联索引级落盘（任务单4 2026-11-11）',
        generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
        elapsed_s=round(time.time() - t0, 1), peak_working_set_mib=peak_mem_mib(),
        env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                 numpy=np.__version__, joblib=joblib.__version__, n_jobs=1,
                 machine=platform.node()),
        protocol=dict(q=Q, gate='T (cnt>q+1 或 novel_rate>max(q,1e-6))', win=1.0,
                      benign_split='normal.ts<=quantile(0.5) 为训练半（与 a1 同）',
                      rf=dict(n_estimators=200, random_state=0, n_jobs=1,
                              train_rows=int(len(sel)), pos=int(ytr_all[sel].sum()),
                              neg=int((ytr_all[sel] == 0).sum()))),
        thresholds=dict(novel=th_nov, cnt_med=float(np.median(th_cnt)),
                        cnt=[float(x) for x in th_cnt]),
        prior=dict(ids=int(n),
                   nom_sha256=nom_sha, nom_method='json.dumps({id:int(median_interval)}, sort_keys)',
                   pmt_sha256=pmt_sha, pmt_method='pmt.sort_index().to_csv(float_format=%.17g)',
                   benign_train_buckets=int(len(XnA)), benign_test_buckets=int(len(XnB))),
        per_capture=cap_meta,
        training_sel=[int(x) for x in sel],
        acceptance=dict(cascade=pooled['cascade'], expected_cascade=EXP_CASCADE,
                        gate_only=pooled['gate_only'], expected_gate_only=EXP_GATEONLY,
                        majority_positives=maj_pos, expected_majority_positives=EXP_MAJ_POS,
                        passed=all_ok),
        files=dict(a1_buckets_npz_sha256=npz_sha, a1_model_joblib_sha256=model_sha))
    with open(os.path.join(OUTDIR, 'a1_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    log(f'C4-A1 DONE elapsed={time.time() - t0:.1f}s peak_mem={peak_mem_mib() or 0:.0f}MiB', LOGP)
    if not all_ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
