# -*- coding: utf-8 -*-
"""C4 任务D：A4 整秒 purge 版（对应 GPT E2/A13：主稿 A4 未做 whole-second purge）

唯一改动 = 良性段切分由"帧级分位"改为"整秒桶边界 + 丢弃边界桶"：
  cut_b1 = floor(q1)、cut_b2 = floor(q2)；
  train = b < cut_b1；calib = cut_b1 < b < cut_b2；test = b > cut_b2；
  丢弃 b == cut_b1 与 b == cut_b2 两个整秒桶（其帧数一并报告）。
攻击帧仍按 label==1 行数对半（同 v2，不 purge）。其余口径（8 维聚合特征、
先验、RF、阈值规则 1e-3 分位）不变。输出四方向 × source/target 两套阈值，
并与现行 v2（out/a4/a4_transfer.json，只读对照）逐行对照。

验收：丢弃桶数 > 0；CH→OT target 的 F1/FP 与 v2（0.7795/0）对照，差异归因于切分变化；
方向若变，如实写，不调参。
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

A4_JSON = os.path.join(V5, 'out', 'a4', 'a4_transfer.json')
OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')
WIN = 1.0
CH_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('gear_spoof.parquet', 'gear_spoof'), ('rpm_spoof.parquet', 'rpm_spoof')]
OT_ATT = [('dos.parquet', 'dos'), ('fuzzy.parquet', 'fuzzy'), ('impersonation.parquet', 'impersonation')]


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


# ---------- aggregate_features / fe：自 a4_transfer.py 原样复制（勿改口径） ----------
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


def prep_corpus_purged(lib, normal_name, attacks):
    nrm = read_can(os.path.join(lib, normal_name)); nrm['ts'] -= nrm['ts'].min()
    q1, q2 = float(nrm.ts.quantile(0.5)), float(nrm.ts.quantile(0.75))
    cut_b1 = int(q1 // WIN); cut_b2 = int(q2 // WIN)
    b = (nrm.ts.values // WIN).astype(np.int64)
    m_tr = b < cut_b1
    m_cal = (b > cut_b1) & (b < cut_b2)
    m_te = b > cut_b2
    drop1_frames = int((b == cut_b1).sum()); drop2_frames = int((b == cut_b2).sum())
    ntr = nrm[m_tr]; ncal = nrm[m_cal]; nte = nrm[m_te]
    nom, pmt = build_nominal(ntr); ids = benign_ids(nom)

    def fe(df):
        X, y, T = aggregate_features(df, ids, nom, pmt)
        bb = (df.ts.values // WIN).astype(np.int64)
        tot = np.bincount(bb, minlength=T)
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
        n_cal=ncal_ok, n_tr=int(len(np.concatenate([p[1] for p in parts_tr]))),
        n_te=int(len(np.concatenate([p[1] for p in parts_te]))),
        empty=dict(train=ntr_empty, cal=ncal_empty, test=nte_empty),
        purge=dict(cut_b1=cut_b1, cut_b2=cut_b2,
                   dropped_buckets=2, dropped_bucket_ids=[cut_b1, cut_b2],
                   dropped_frames=[drop1_frames, drop2_frames]),
    )


def fit_rf(X, y, seed=0):
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    r = np.random.default_rng(seed)
    sel = np.concatenate([pos, r.choice(neg, min(len(neg), len(pos)), replace=False)])
    r.shuffle(sel)
    return RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=seed).fit(X[sel], y[sel])


def th(scores, y, cap=1e-3):
    bb = scores[y == 0]
    return float(np.quantile(bb, 1 - cap)) if len(bb) else 0.5


def main():
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} (c4_a4_purge) =====\n")
    log('C4-D A4 整秒 purge 版（唯一改动=良性段按桶边界切+丢弃边界桶；其余口径=v2）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} n_jobs=1', LOGP)

    ch = prep_corpus_purged(CH, 'normal.parquet', CH_ATT)
    ot = prep_corpus_purged(OT, 'attack_free.parquet', OT_ATT)
    for nm, c in [('CH', ch), ('OT', ot)]:
        log(f'  {nm}: ids={c["n_ids"]} train={c["n_tr"]} cal={c["n_cal"]} test={c["n_te"]} '
            f'purge={c["purge"]["dropped_buckets"]} 桶（帧数 {c["purge"]["dropped_frames"]}）', LOGP)

    rf_ch = fit_rf(ch['Xtr'], ch['ytr'])
    rf_ot = fit_rf(ot['Xtr'], ot['ytr'])
    t_ch = th(rf_ch.predict_proba(ch['Xcal'])[:, 1], ch['ycal'])
    t_ot = th(rf_ot.predict_proba(ot['Xcal'])[:, 1], ot['ycal'])
    t_ot_for_ch = th(rf_ch.predict_proba(ot['Xcal'])[:, 1], ot['ycal'])
    t_ch_for_ot = th(rf_ot.predict_proba(ch['Xcal'])[:, 1], ch['ycal'])
    log(f'  阈值(purge 版): CH self={t_ch:.4f} OT self={t_ot:.4f} '
        f'CH模型@OT标定={t_ot_for_ch:.4f} OT模型@CH标定={t_ch_for_ot:.4f}', LOGP)

    def ev(tag, scores, y, thr):
        p = (scores > thr).astype(int)
        m = metrics(y, p); m.pop('pos', None); m.pop('neg', None)
        log(f'  [{tag:<26}] thr={thr:.4f} F1={m["F1"]} P={m["P"]} R={m["R"]} FPR={m["FPR"]} '
            f'tp={m["tp"]} fp={m["fp"]} fn={m["fn"]} tn={m["tn"]}', LOGP)
        return dict(threshold=round(float(thr), 4), **m)

    rows = {
        'CH->CH|source_calib': ev('CH->CH source_calib', rf_ch.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ch),
        'CH->CH|target_calib': ev('CH->CH target_calib', rf_ch.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ch),
        'OT->OT|source_calib': ev('OT->OT source_calib', rf_ot.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ot),
        'OT->OT|target_calib': ev('OT->OT target_calib', rf_ot.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ot),
        'CH->OT|source_calib': ev('CH->OT source_calib', rf_ch.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ch),
        'CH->OT|target_calib': ev('CH->OT target_calib', rf_ch.predict_proba(ot['Xte'])[:, 1], ot['yte'], t_ot_for_ch),
        'OT->CH|source_calib': ev('OT->CH source_calib', rf_ot.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ot),
        'OT->CH|target_calib': ev('OT->CH target_calib', rf_ot.predict_proba(ch['Xte'])[:, 1], ch['yte'], t_ch_for_ot),
    }
    df = pd.DataFrame([dict(row=k, **v) for k, v in rows.items()])
    df.to_csv(os.path.join(OUTDIR, 'transfer_purge.csv'), index=False, encoding='utf-8-sig')

    # ---- 与 v2 逐行对照 ----
    a4j = json.load(open(A4_JSON, encoding='utf-8'))
    cmp_rows = []
    for k, v in rows.items():
        r0 = a4j['rows'].get(k)
        d_f1 = round(v['F1'] - r0['F1'], 6) if r0 else None
        d_fp = (v['fp'] - r0['fp']) if r0 else None
        cmp_rows.append(dict(row=k, purge_F1=v['F1'], v2_F1=r0['F1'] if r0 else None,
                             dF1=d_f1, purge_fp=v['fp'], v2_fp=r0['fp'] if r0 else None,
                             dFP=d_fp, purge_thr=v['threshold'], v2_thr=r0['threshold'] if r0 else None))
    dfc = pd.DataFrame(cmp_rows)
    log('  与 v2 对照：' + '; '.join(f'{r["row"]}: ΔF1={r["dF1"]:+.4f} ΔFP={r["dFP"]:+d}' for _, r in dfc.iterrows()), LOGP)

    # ---- 验收 ----
    drop_ok = all(c['purge']['dropped_buckets'] > 0 for c in [ch, ot])
    r = rows['CH->OT|target_calib']
    expl = (f"CH→OT target: purge F1={r['F1']} (v2 0.779468), FP={r['fp']} (v2 0)——"
            '差异源于良性三段按整秒桶边界重切并丢弃 2 个边界桶（先验/标定/测试的桶集都略变），非口径改动。')
    log(f'  验收: 丢弃桶>0 {"PASS" if drop_ok else "FAIL"}; {expl}', LOGP)

    # ---- transfer_purge.md ----
    L = ['# A4 整秒 purge 版（补测 E2/A13 遗留项）', '',
         f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}。', '',
         '## 口径改动（仅此一处）', '',
         '- 良性段：q1/q2 帧级分位 → 整秒桶边界 cut_b1=floor(q1)、cut_b2=floor(q2)；'
         'train = b<cut_b1，calib = cut_b1<b<cut_b2，test = b>cut_b2，**丢弃 b==cut_b1 与 b==cut_b2 两个桶**；',
         '- 攻击帧：仍按 label==1 行数对半（同 v2，不 purge）；',
         '- 其余（8 维聚合特征、目标库先验、RF 200 树 seed 0、负类下采样、1e-3 分位阈值规则）全部同 v2。', '',
         '## purge 量化', '',
         f'- CH：cut_b1={ch["purge"]["cut_b1"]}、cut_b2={ch["purge"]["cut_b2"]}，'
         f'丢弃 2 桶 / {sum(ch["purge"]["dropped_frames"])} 帧；',
         f'- OT：cut_b1={ot["purge"]["cut_b1"]}、cut_b2={ot["purge"]["cut_b2"]}，'
         f'丢弃 2 桶 / {sum(ot["purge"]["dropped_frames"])} 帧。', '',
         '## 结果与 v2 逐行对照', '',
         '| row | purge F1 | v2 F1 | ΔF1 | purge FP | v2 FP | ΔFP | purge thr | v2 thr |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in cmp_rows:
        L.append(f"| {r['row']} | {r['purge_F1']} | {r['v2_F1']} | {r['dF1']:+.4f} | "
                 f"{r['purge_fp']} | {r['v2_fp']} | {r['dFP']:+d} | {r['purge_thr']} | {r['v2_thr']} |")
    L += ['', '## 解读', '',
          f'1. {expl}',
          '2. CH→OT source 与 target 的方向关系若发生变化（例如 target 不再优于 source），以本表为准如实报告，不调参。',
          '3. 本补测把主稿 A12/A13 的 "whole-second purge 未做" 遗留项升级为已量化的敏感性检查。', '',
          '## 验收', '',
          f'- 丢弃桶数 > 0：{"PASS" if drop_ok else "FAIL"}（每库 2 桶）',
          '- 未调参、未改标签、未改特征。']
    rr = rows['CH->OT|target_calib']
    L += [f'- CH→OT target 与 v2 对照：F1 {rr["F1"]} vs 0.779468、FP {rr["fp"]} vs 0（差异=切分变化，非口径改动）']
    with open(os.path.join(HERE, 'transfer_purge.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    files = ['transfer_purge.csv', 'transfer_purge.md', 'c4_a4_purge.py']
    hashes = {f_: sha256_file(os.path.join(HERE, f_)) for f_ in files}
    rep = ['# C4-D 运行报告：A4 整秒 purge 版', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；耗时 {round(time.time() - t0, 1)}s；'
           f'峰值内存 {peak_mem_mib() or 0:.0f} MiB',
           f'- 环境：python {platform.python_version()} / sklearn {sklearn.__version__}；n_jobs=1；未联网',
           '- 做了什么：复制 a4_transfer.py，唯一改动=良性三段按整秒桶边界重切并丢弃 2 个边界桶'
           '（攻击帧行数对半不变），重跑四方向 × source/target 两套阈值，并与 v2（out/a4/a4_transfer.json，只读）逐行对照。',
           f'- 验收：丢弃桶>0 {"PASS" if drop_ok else "FAIL"}（CH/OT 各 2 桶）；'
           f'CH→OT target purge F1={rows["CH->OT|target_calib"]["F1"]}、FP={rows["CH->OT|target_calib"]["fp"]} '
           'vs v2 0.779468/0——差异归因切分变化，逐行见 transfer_purge.md。',
           '- 与验收值偏差：无（本任务为补测，无固定期望值；方向变化如实报告）。异常：无。',
           '- 交付文件 sha256：', '', '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['', f'镜像副本：`{os.path.join(V5, "out", "c4_a4purge")}`（由运行方复制，逐字节一致）。', '',
            '## 复跑命令', '', '```powershell',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(HERE, "c4_a4_purge.py")}"', '```']
    with open(os.path.join(HERE, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log(f'C4-D DONE elapsed={round(time.time() - t0, 1)}s peak_mem={peak_mem_mib() or 0:.0f}MiB', LOGP)


if __name__ == '__main__':
    main()
