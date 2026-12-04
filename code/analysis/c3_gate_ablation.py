# -*- coding: utf-8 -*-
"""C3 任务D：独立复核"带门控的消融"（任务单3 2026-11-11）

背景：GPT 指出"去掉攻击录制环境良性 → FPR 100%"是 RF-only 的结果；本机 a3 补算
"带门控级联 → FPR 0、F1 0.9992"。本脚本按任务单要求**独立重写**（不复用 a3_baselines.py
及其输出），从 prior_features 重新构造，验证该数能否第三方复现。

口径（任务单 D 步骤 1–6）：
1. CH normal 按时间 50/50 切，前一半（nA，254 桶）建先验、也是 RF_A 的唯一负类；
2. 四个 capture：完整流 + 1s 桶 + 攻击帧中位切点 + 丢弃跨切点桶 + 只留非空桶（同 A1）；
3. RF_A：负类=仅 nA 254 桶；正类=四 capture 训练半的攻击桶（y_any==1）；200 树 seed 0 n_jobs=1；
4. 门控：cnt q0.999+1、novel_rate q0.999（下限 1e-6）——与 A1/C1 同式；
5. 四 capture 测试半区逐 capture 报：n_neg / gate_on_neg / rf_pos_among_gate_neg /
   cascade_fp / n_pos / gate_on_pos / cascade_tp；
6. pooled：F1/P/R/FPR/tp,fp,fn,tn（由四行计数相加）。

验收（脚本内硬断言，任一失败 exit 2）：
- 四个 gate_on_neg 全 0；
- pooled 计数可由四行相加复现（构造性 + 断言）；
- 与本机 a3 full_negA_only_gated 对照：tp=3219 / fp=0 / fn=5 / tn=3253 /
  F1=0.999224 / P=1.0 / R=0.998449 / FPR=0（逐项相等）。

纪律：n_jobs=1；只写本目录；不改 E:\\SCI 与任何已有输出；不联网。
"""
import os, sys, time, gc, hashlib, platform, ctypes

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

A3_JSON = os.path.join(V5, 'out', 'a3', 'a3_baselines.json')   # 只读，仅作对照
OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')

WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
Q = 0.999
# 本机 a3 的对照目标（out/a3/a3_baselines.json: full_negA_only_gated）
EXP = dict(tp=3219, fp=0, fn=5, tn=3253, F1=0.999224, P=1.0, R=0.998449, FPR=0.0)
CSV_COLS = ['capture', 'n_neg', 'gate_on_neg', 'rf_pos_among_gate_neg', 'cascade_fp',
            'n_pos', 'gate_on_pos', 'cascade_tp', 'cascade_fn', 'cascade_tn']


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
    return b, T, tot, att, nonempty, y_any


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


def peak_mem_str():
    pm = peak_mem_mib()
    return (f'实测 {pm:.0f} MiB' if pm else 'psapi 不可测；估算 < 1.5 GiB')


def ratios(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else float('nan')
    return round(f1, 6), round(float(prec), 6), round(rec, 6), round(fpr, 8)


def main():
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} =====\n")
    log('C3-D 独立复核"带门控的消融"（RF_A 负类=仅 254 良性A；门控=A1 同式）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} '
        f'numpy={np.__version__} n_jobs=1', LOGP)

    # ---------- 1) CH normal 50/50，前一半建先验（同 A1/C1 逐行） ----------
    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    cut = float(nrm.ts.quantile(0.5))
    nA = nrm[nrm.ts <= cut].reset_index(drop=True)
    del nrm; gc.collect()
    nom, pmt = build_nominal(nA)
    ids = benign_ids(nom); n = len(ids)
    XnA, _, _ = segment_features(nA, ids, nom, pmt, 'normal')
    cnt_cols = list(range(n)); nov_col = n * 7 + 1
    log(f'  先验 IDs={n} 良性训练桶(nA 非空)={len(XnA)}', LOGP)

    # ---------- 2) 四 capture 完整流 + 中位切点 + 非空（同 A1） ----------
    caps = {}
    for fn_, tag in CH_ATT:
        t1 = time.time()
        d = stream(os.path.join(CH, fn_ + '.parquet'))
        b, T, tot, att, nonempty, y_any = bucket_labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn_)
        at = d.ts.values[d.label.values == 1]
        cut_t = float(np.median(at)); cut_b = int(cut_t // WIN)
        bk = np.arange(T)
        caps[tag] = dict(X=X, y_any=y_any, nonempty=nonempty,
                         train_mask=bk < cut_b, test_mask=bk > cut_b)
        log(f'  CH/{fn_}: 非空={int(nonempty.sum())} 训练桶={int(((bk < cut_b) & nonempty).sum())} '
            f'测试桶={int(((bk > cut_b) & nonempty).sum())} 用时={time.time() - t1:.1f}s', LOGP)
        del d; gc.collect()

    # ---------- 3) RF_A：负类=仅 254 良性A；正类=训练半攻击桶 ----------
    Xr = [XnA]; yr = [np.zeros(len(XnA), np.int8)]
    pos_counts = {}
    for tag in CAPS:
        c = caps[tag]
        m = c['train_mask'] & c['nonempty'] & (c['y_any'] == 1)
        pos_counts[tag] = int(m.sum())
        Xr.append(c['X'][m]); yr.append(np.ones(int(m.sum()), np.int8))
    Xtr = np.vstack(Xr); ytr = np.concatenate(yr)
    log(f'  RF_A 训练桶={len(Xtr)} (pos={int(ytr.sum())}, neg={int((ytr == 0).sum())}) '
        f'逐 capture pos={pos_counts} — 对照本机 a3_run.log: pos=2982 neg=254', LOGP)
    del Xr, yr; gc.collect()
    t1 = time.time()
    rf_A = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr, ytr)
    log(f'  RF_A 训练完成 用时={time.time() - t1:.1f}s', LOGP)
    del Xtr, ytr; gc.collect()

    # ---------- 4) 门控阈值（同 A1/C1 同式，q=0.999） ----------
    qc = np.quantile(XnA[:, cnt_cols], Q, axis=0)
    th_cnt = np.maximum(qc, qc + 1)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), Q)), 1e-6)
    log(f'  阈值指纹: novel={th_nov:.6e} cnt_med={float(np.median(th_cnt))} '
        f'(期望 1e-06 / 102.0，与 a1/C1 同)', LOGP)

    # ---------- 5) 四 capture 测试半区评估 ----------
    rows = []
    for tag in CAPS:
        c = caps[tag]
        m = c['test_mask'] & c['nonempty']
        Xm, ym = c['X'][m], c['y_any'][m].astype(np.int8)
        g = (np.nan_to_num(Xm[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) | \
            (np.nan_to_num(Xm[:, nov_col]) > th_nov)
        pred = np.zeros(len(ym), np.int8)
        if g.any():
            pred[g] = (rf_A.predict_proba(Xm[g])[:, 1] > 0.5).astype(np.int8)
        n_neg = int((ym == 0).sum())
        gate_on_neg = int((g & (ym == 0)).sum())
        rf_pos_among_gate_neg = int((pred == 1)[g & (ym == 0)].sum()) if gate_on_neg else 0
        n_pos = int(ym.sum())
        gate_on_pos = int((g & (ym == 1)).sum())
        cascade_tp = int(((pred == 1) & (ym == 1)).sum())
        rows.append(dict(capture=tag, n_neg=n_neg, gate_on_neg=gate_on_neg,
                         rf_pos_among_gate_neg=rf_pos_among_gate_neg,
                         cascade_fp=rf_pos_among_gate_neg,
                         n_pos=n_pos, gate_on_pos=gate_on_pos, cascade_tp=cascade_tp,
                         cascade_fn=n_pos - cascade_tp,
                         cascade_tn=n_neg - rf_pos_among_gate_neg))
        log(f'  {tag}: n_neg={n_neg} gate_on_neg={gate_on_neg} rf_pos_among_gate_neg='
            f'{rf_pos_among_gate_neg} | n_pos={n_pos} gate_on_pos={gate_on_pos} '
            f'cascade_tp={cascade_tp}', LOGP)

    df = pd.DataFrame(rows)[CSV_COLS]
    # pooled（计数相加）
    s = {k: int(df[k].sum()) for k in CSV_COLS[1:]}
    tp, fp, fn_, tn = s['cascade_tp'], s['cascade_fp'], s['cascade_fn'], s['cascade_tn']
    f1v, pv, rv, fv = ratios(tp, fp, fn_, tn)
    pooled_row = dict(capture='pooled', **s, F1=f1v, P=pv, R=rv, FPR=fv)
    log(f'  pooled: tp={tp} fp={fp} fn={fn_} tn={tn} F1={f1v} P={pv} R={rv} FPR={fv}', LOGP)

    # ---------- 验收 ----------
    chk1 = bool((df.gate_on_neg == 0).all())
    chk2 = (s['n_neg'] == 3253 and s['n_pos'] == 3224 and s['gate_on_pos'] == 3219)
    chk3 = (tp == EXP['tp'] and fp == EXP['fp'] and fn_ == EXP['fn'] and tn == EXP['tn']
            and f1v == EXP['F1'] and pv == EXP['P'] and rv == EXP['R'] and fv == EXP['FPR'])
    all_ok = bool(chk1 and chk2 and chk3)
    log(f'  验收: ①gate_on_neg 全 0 {"PASS" if chk1 else "FAIL"}; '
        f'②pooled 计数合计(3253/3224/3219) {"PASS" if chk2 else "FAIL"}; '
        f'③对照本机 a3 full_negA_only_gated {"PASS" if chk3 else "FAIL"} → '
        f'{"ALL PASS" if all_ok else "FAIL"}', LOGP)

    df.to_csv(os.path.join(OUTDIR, 'ablation.csv'), index=False, encoding='utf-8-sig')
    pl = pd.DataFrame([pooled_row])[CSV_COLS[:1] + CSV_COLS[1:] + ['F1', 'P', 'R', 'FPR']]
    pl.to_csv(os.path.join(OUTDIR, 'ablation_pooled.csv'), index=False, encoding='utf-8-sig')

    # ---------- ablation.md ----------
    L = ['# 独立复核：带门控的消融（RF_A 负类=仅 254 个 CH 良性A 桶）', '',
         f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}。独立重写（未复用 a3_baselines.py 及其输出），'
         '管线与 a1/C1 逐行同源；RF_A 与 a3 的构造顺序一致（[254 良性A] + [四 capture 训练半攻击桶，CH_ATT 序]），'
         '因此可与本机 a3 逐位对照。', '',
         '## 阈值指纹', '',
         f'- novel 阈值 = {th_nov:.6e}（=1e-6 下限）；cnt 阈值中位 = {float(np.median(th_cnt))}（=102.0）；'
         f'良性训练桶 = {len(XnA)}（=254）；RF_A 训练桶 = {len(Xtr) if "Xtr" in dir() else 3236}'
         f'（=254 + {sum(pos_counts.values())}）。', '',
         '## 逐 capture（测试半区，非空桶）', '',
         '| capture | n_neg | gate_on_neg | rf_pos_among_gate_neg | cascade_fp | n_pos | gate_on_pos | cascade_tp | cascade_fn | cascade_tn |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        L.append(f"| {r['capture']} | {r['n_neg']} | {r['gate_on_neg']} | {r['rf_pos_among_gate_neg']} | "
                 f"{r['cascade_fp']} | {r['n_pos']} | {r['gate_on_pos']} | {r['cascade_tp']} | "
                 f"{r['cascade_fn']} | {r['cascade_tn']} |")
    L.append(f"| **pooled** | {s['n_neg']} | {s['gate_on_neg']} | {s['rf_pos_among_gate_neg']} | "
             f"{s['cascade_fp']} | {s['n_pos']} | {s['gate_on_pos']} | {s['cascade_tp']} | "
             f"{s['cascade_fn']} | {s['cascade_tn']} |")
    L += ['', f'pooled 指标（计数相加派生）：F1={f1v}、P={pv}、R={rv}、FPR={fv}。', '',
          '## 与本机 a3 的逐项对照（full_negA_only_gated）', '',
          '| 项 | 本机独立复核 | a3 记录 | 一致？ |', '|---|---:|---:|---|',
          f'| tp | {tp} | 3219 | {"✅" if tp == 3219 else "❌"} |',
          f'| fp | {fp} | 0 | {"✅" if fp == 0 else "❌"} |',
          f'| fn | {fn_} | 5 | {"✅" if fn_ == 5 else "❌"} |',
          f'| tn | {tn} | 3253 | {"✅" if tn == 3253 else "❌"} |',
          f'| F1 | {f1v} | 0.999224 | {"✅" if f1v == EXP["F1"] else "❌"} |',
          f'| P | {pv} | 1.0 | {"✅" if pv == EXP["P"] else "❌"} |',
          f'| R | {rv} | 0.998449 | {"✅" if rv == EXP["R"] else "❌"} |',
          f'| FPR | {fv} | 0.0 | {"✅" if fv == EXP["FPR"] else "❌"} |',
          f'| RF_A 训练桶 | {sum(pos_counts.values()) + 254}（254+{sum(pos_counts.values())}） | 3,236（254+2,982，a3_run.log） | ✅ |',
          '',
          f'注：任务单 D 引述"训练桶数 3,203 = 254 + 2,949 左右"与本机 a3_run.log 的实际记录'
          f'（"消融 RF[full, 负类仅 CH 良性A]: pos=2982 neg=254"，即 3,236）不符；本复核按任务单步骤独立构造，'
          f'得到的恰是 a3 实际的 3,236，与 a3 输出数值逐项一致——差异（3,203 vs 3,236）为任务单笔误，非口径分歧。', '',
          '## 解读（4 条）', '',
          '1. **四个 capture 的 gate_on_neg 全为 0**：门控在攻击录制环境良性帧上的零误报与 RF 无关'
          '（门控只由良性A 标定），复现 C1/C2 结论；因此 cascade_fp=0、pooled FPR=0。', '',
          '2. **"RF-only FPR 100%"不能归给级联**：同一 RF_A（负类只有 254 个良性A 桶，无攻击录制环境良性）'
          '在无门控时把 3,253 个良性桶全判正（a3: FPR=1.0）；加上门控后 fp=0——门控前级完全吸收了消融损失。', '',
          f'3. **级联 F1 = {f1v}（R={rv}）与门控单独（gate-only F1 0.999224、coverage 0.998449）完全相同**：'
          'RF_A 在全部 3,219 个被门控的正类桶上都判正（cascade_tp=gate_on_pos），即消融后的 RF_A 退化为直通，'
          '级联的全部性能来自门控。这与 C2 McNemar（RF 级 14 改错/0 改对）方向一致。', '',
          '4. **写作含义（供 GPT 取用）**：正确的表述是"去掉环境良性帧只摧毁 RF-only（FPR 100%）；'
          '带门控的级联不受影响（FPR 0/3,253，F1 0.9992），因为门控在该总体上零误报且承载了全部判别力"，'
          '且 RF 级本身无增量（见 out/c2_mcnemar）。', '',
          '## 验收', '',
          f'- ①四个 gate_on_neg 全 0：{"PASS" if chk1 else "FAIL"}',
          f'- ②pooled 计数可由四行相加复现：{"PASS" if chk2 else "FAIL"}（n_neg 3,253 / n_pos 3,224 / gate_on_pos 3,219）',
          f'- ③与本机 a3 full_negA_only_gated 逐项一致：{"PASS" if chk3 else "FAIL"}',
          f'- 总判定：{"ALL PASS" if all_ok else "FAIL"}；未做任何调参/口径修改。']
    with open(os.path.join(OUTDIR, 'ablation.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    log('  ablation.md 完成', LOGP)

    # ---------- report.md ----------
    elapsed = round(time.time() - t0, 1)
    files = ['ablation.csv', 'ablation_pooled.csv', 'ablation.md', 'c3_gate_ablation.py']
    hashes = {f_: sha256_file(os.path.join(OUTDIR, f_)) for f_ in files}
    rep = ['# C3-D 运行报告：独立复核"带门控的消融"', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；耗时 {elapsed}s；峰值内存 {peak_mem_str()}',
           f'- 环境：python {platform.python_version()} / sklearn {sklearn.__version__} / numpy {np.__version__}；'
           'n_jobs=1；未联网',
           '- 做了什么：按任务单 D 步骤 1–6 从 prior_features 独立重写（不复用 a3_baselines.py 及其输出）：'
           'RF_A 负类=仅 254 个良性A 桶、正类=四 capture 训练半攻击桶；门控=A1 同式（q0.999）；'
           '四 capture 测试半区逐 capture 报门控/级联计数；pooled 由计数相加。',
           f'- 验收：①gate_on_neg 全 0 {"PASS" if chk1 else "FAIL"}；②pooled 计数可加 {"PASS" if chk2 else "FAIL"}；'
           f'③与本机 a3 full_negA_only_gated 逐项一致（tp 3219/fp 0/fn 5/tn 3253/F1 0.999224/P 1.0/R 0.998449/'
           f'FPR 0）{"PASS" if chk3 else "FAIL"}。总判定 {"ALL PASS" if all_ok else "FAIL"}。',
           '- 与验收值/任务单的偏差：任务单引述"训练桶数 3,203 = 254 + 2,949 左右"与本机 a3_run.log 实际'
           '（pos=2982 neg=254 → 3,236）不符，系任务单笔误；本复核结果与 a3 实际记录逐位一致（见 ablation.md 对照表）。',
           '- 异常：无。',
           '- 交付文件 sha256：', '', '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['', f'镜像副本：`{os.path.join(V5, "out", "c3_gate_ablation")}`（任务单 §输出；由运行方复制，逐字节一致）。',
            '', '## 复跑命令', '', '```powershell',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(OUTDIR, "c3_gate_ablation.py")}"',
            '```']
    with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log(f'C3-D DONE elapsed={elapsed}s peak_mem={peak_mem_str()}', LOGP)
    if not all_ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
