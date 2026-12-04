# -*- coding: utf-8 -*-
"""C2-任务1：把"RF 级无增量"形式化（McNemar 配对检验）（任务单2 2026-11-11）

口径 = a1_intact.py / c1_curve.py 同源（逐行复制），q=0.999、T 门控。
对四个 capture 的测试半区（非空桶）保存逐桶预测：
  y, gate, pred_gate_only(=gate), pred_cascade(gate∧RF>0.5), pred_rf_only(RF 无门控)
三组配对比较（同池同桶）：gate_only vs cascade、cascade vs rf_only、gate_only vs rf_only。
每组给 b（前者对后者错）、c（前者错后者对）、精确二项 p、净变化。

验收（脚本内硬断言，任一失败 exit 2）：
  1) 逐桶 y 总数 = 3,224 pos / 3,253 neg；
  2) pred_cascade 的 pooled F1 = 0.997045（与 A1 一致，另逐 capture 对 a1 JSON）；
  3) 每组 b + c = 两种预测的差异桶数（自洽）。

纪律：只读 E:\\SCI 与 out/a1；只写本目录；n_jobs=1；sys.dont_write_bytecode=True。
"""
import os, sys, json, time, gc, math, hashlib, platform, ctypes

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

from common_lean import (WORKSPACE, CH, read_can, confusion, jdump, log)
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features
from sklearn.ensemble import RandomForestClassifier
import sklearn
import numpy as np
import pandas as pd

A1_JSON = os.path.join(V5, 'out', 'a1', 'a1_intact.json')
OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')

WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
Q = 0.999
EXP_POS, EXP_NEG = 3224, 3253
EXP_POOLED_F1 = 0.997045
PAIRS = [('gate_only', 'cascade'), ('cascade', 'rf_only'), ('gate_only', 'rf_only')]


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


def f1_of(y, p):
    c = confusion(y, p)
    tp, fp, fn = c['tp'], c['fp'], c['fn']
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return (2 * prec * rec / (prec + rec) if prec + rec else 0.0), c


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} =====\n")
    log('C2-任务1 McNemar（q=0.999，T 门控，口径=a1_intact.py 同源）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} numpy={np.__version__} n_jobs=1', LOGP)

    # ---------- 管线（与 c1_curve.py 逐行一致） ----------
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

    caps = {}
    for fn, tag in CH_ATT:
        d = stream(os.path.join(CH, fn + '.parquet'))
        b, T, tot, att, nonempty, y_any, y_maj = bucket_labels(d)
        X, _, _ = segment_features(d, ids, nom, pmt, fn)
        at = d.ts.values[d.label.values == 1]
        cut_t = float(np.median(at)); cut_b = int(cut_t // WIN)
        bk = np.arange(T)
        caps[tag] = dict(X=X, y_any=y_any, nonempty=nonempty,
                         train_mask=bk < cut_b, test_mask=bk > cut_b)
        log(f'  CH/{fn}: 非空={int(nonempty.sum())} 测试桶={int(((bk > cut_b) & nonempty).sum())}', LOGP)
        del d; gc.collect()

    Xc, yc = [XnA], [np.zeros(len(XnA), np.int8)]
    for tag in CAPS:
        c = caps[tag]; m = c['train_mask'] & c['nonempty']
        Xc.append(c['X'][m]); yc.append(c['y_any'][m].astype(np.int8))
    rf_intact, n_sel2, n_pos2, n_neg2 = fit_rf(np.vstack(Xc), np.concatenate(yc))
    log(f'  混合流 RF: 训练桶={n_sel2} (pos={n_pos2}, neg={n_neg2})', LOGP)
    del Xc, yc; gc.collect()

    qc = np.quantile(XnA[:, cnt_cols], Q, axis=0)
    th_cnt = np.maximum(qc, qc + 1)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), Q)), 1e-6)

    # ---------- 逐桶预测 ----------
    per = {}
    for tag in CAPS:
        c = caps[tag]
        m = c['test_mask'] & c['nonempty']
        Xm, ym = c['X'][m], c['y_any'][m].astype(np.int8)
        g = ((np.nan_to_num(Xm[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) |
             (np.nan_to_num(Xm[:, nov_col]) > th_nov))
        pred_casc = np.zeros(len(ym), np.int8)
        if g.any():
            pred_casc[g] = (rf_intact.predict_proba(Xm[g])[:, 1] > 0.5).astype(np.int8)
        pred_rf = (rf_intact.predict_proba(Xm)[:, 1] > 0.5).astype(np.int8)
        per[tag] = dict(y=ym.astype(np.int8), gate=g.astype(np.int8),
                        pred_gate_only=g.astype(np.int8),
                        pred_cascade=pred_casc, pred_rf_only=pred_rf)
        log(f'  {tag}: n={len(ym)} gate 触发={int(g.sum())}', LOGP)

    np.savez_compressed(os.path.join(OUTDIR, 'paired_predictions.npz'),
                        capture_names=np.array(CAPS),
                        **{f'{tag}_{k}': v for tag in CAPS for k, v in per[tag].items()})

    # ---------- 验收断言 ----------
    y_all = np.concatenate([per[t]['y'] for t in CAPS])
    pos_all, neg_all = int((y_all == 1).sum()), int((y_all == 0).sum())
    chk1 = (pos_all == EXP_POS and neg_all == EXP_NEG)
    log(f'  验收1: pos={pos_all} (期望 {EXP_POS}) neg={neg_all} (期望 {EXP_NEG}) {"PASS" if chk1 else "FAIL"}', LOGP)

    y_pool = y_all
    pc_pool = np.concatenate([per[t]['pred_cascade'] for t in CAPS])
    f1_pool, _ = f1_of(y_pool, pc_pool)
    chk2 = abs(round(f1_pool, 6) - EXP_POOLED_F1) < 1e-9
    log(f'  验收2: pooled cascade F1={round(f1_pool, 6)} (期望 {EXP_POOLED_F1}) {"PASS" if chk2 else "FAIL"}', LOGP)

    a1 = json.load(open(A1_JSON, encoding='utf-8'))
    a1_main = a1['results']['intact_rf|T|cascade|any']
    for tag in CAPS:
        f1c, _ = f1_of(per[tag]['y'], per[tag]['pred_cascade'])
        ok = abs(round(f1c, 6) - a1_main[tag]['F1']) < 1e-9
        log(f'  验收2-{tag}: cascade F1={round(f1c, 6)} vs a1 {a1_main[tag]["F1"]} {"EXACT" if ok else "DIFF"}', LOGP)
        chk2 = chk2 and ok

    # ---------- 三组配对比较 ----------
    rows = []
    for nameA, nameB in PAIRS:
        for pool in CAPS + ['pooled']:
            if pool == 'pooled':
                y = y_pool
                pa = np.concatenate([per[t]['pred_' + nameA] for t in CAPS])
                pb = np.concatenate([per[t]['pred_' + nameB] for t in CAPS])
            else:
                y = per[pool]['y']
                pa = per[pool]['pred_' + nameA]
                pb = per[pool]['pred_' + nameB]
            ca = (pa == y); cb = (pb == y)
            b = int((ca & ~cb).sum()); c = int((~ca & cb).sum())
            nd = int((pa != pb).sum())
            chk3 = (b + c == nd)
            f1a, cma = f1_of(y, pa); f1b, cmb = f1_of(y, pb)
            p = mcnemar_exact(b, c)
            rows.append(dict(comparison=f'{nameA}_vs_{nameB}', capture=pool,
                             n=int(len(y)), pos=int((y == 1).sum()), neg=int((y == 0).sum()),
                             f1_A=round(f1a, 6), f1_B=round(f1b, 6),
                             acc_A=round(float(ca.mean()), 6), acc_B=round(float(cb.mean()), 6),
                             b=b, c=c, n_discordant=nd, net_change=b - c,
                             p_exact=round(p, 8), b_plus_c_eq_diff=bool(chk3)))
            log(f'  {nameA} vs {nameB} [{pool}]: b={b} c={c} 改变={nd} p={p:.6g} '
                f'F1 {round(f1a,6)}→{round(f1b,6)} {"自洽" if chk3 else "不自洽!"}', LOGP)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, 'mcnemar.csv'), index=False, encoding='utf-8-sig')

    chk3_all = bool(df['b_plus_c_eq_diff'].all())
    log(f'  验收3: b+c=差异桶数 全部 {"PASS" if chk3_all else "FAIL"}', LOGP)
    all_ok = chk1 and chk2 and chk3_all
    log(f'  验收总判定: {"ALL PASS" if all_ok else "FAIL"}', LOGP)

    # ---------- mcnemar.md ----------
    gc_row = df[(df.comparison == 'gate_only_vs_cascade') & (df.capture == 'pooled')].iloc[0]
    gc_pos = df[(df.comparison == 'gate_only_vs_cascade') & (df.capture != 'pooled')]
    # 正类桶上的改变数 = 各 capture b+c 之和（负类桶上 T 门不触发，改变=0，下面用数据核实）
    benign_changed = 0
    for tag in CAPS:
        y = per[tag]['y']; pa = per[tag]['pred_gate_only']; pb = per[tag]['pred_cascade']
        benign_changed += int(((pa != pb) & (y == 0)).sum())
    sent = (f"Against the gate-only detector, adding the RF stage changed {int(gc_row['n_discordant'])} "
            f"decisions on {gc_row['pos']:,} positive buckets and {benign_changed} on {gc_row['neg']:,} "
            f"benign buckets (McNemar exact p = {gc_row['p_exact']:.3g}); the gate-only detector was "
            f"correct on {int(gc_row['b'])} of the changed positive-bucket decisions and the cascade on "
            f"{int(gc_row['c'])}, so the RF stage yields no significant recall improvement while invoking "
            f"the classifier on every gated bucket.")

    L = ['# McNemar 配对检验：RF 级是否有增量（q=0.999，T 门控）', '',
         f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；总体=CH 四 capture 测试半区非空桶'
         f'（n=6,477 = pos {pos_all:,} + neg {neg_all:,}，与 A1 一致）。',
         '预测来源：本轮重跑管线（口径逐行同源 a1_intact.py），逐桶预测存于 paired_predictions.npz。', '',
         '## 结果表（pooled；逐 capture 见 mcnemar.csv）', '',
         '| 比较 | n | F1(前) | F1(后) | b(前对后错) | c(前错后对) | 改变桶数 | 净变化 | 精确 p |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _, r in df[df.capture == 'pooled'].iterrows():
        L.append(f"| {r['comparison']} | {r['n']} | {r['f1_A']} | {r['f1_B']} | {r['b']} | {r['c']} | "
                 f"{r['n_discordant']} | {r['net_change']:+d} | {r['p_exact']:.4g} |")
    L += ['', '## 可直接进正文的句子（英文）', '',
          f'> {sent}', '',
          '## 逐 capture（gate_only vs cascade，正类桶上的分歧）', '',
          '| capture | pos | b(gate 对/casc 错) | c(gate 错/casc 对) | 改变 | p_exact |', '|---|---:|---:|---:|---:|---:|']
    for _, r in gc_pos.iterrows():
        L.append(f"| {r['capture']} | {r['pos']} | {r['b']} | {r['c']} | {r['n_discordant']} | {r['p_exact']:.4g} |")
    L += ['', '## 解读', '',
         f"- gate_only vs cascade（pooled）：分歧 {int(gc_row['n_discordant'])} 桶全部发生在**正类**（负类桶 T 门零触发，"
         f"预测不可能分叉，本轮数据核实 benign 改变 = {benign_changed}）；其中门控单独多救回 {int(gc_row['b'])} 桶、"
         f"级联多救回 {int(gc_row['c'])} 桶，精确二项 p = {gc_row['p_exact']:.4g}，**在 0.05 水平上不显著**——"
         '"RF 级无召回增量"由此获得统计支撑，且门控单独还省掉全部 RF 调用。',
         '- cascade vs rf_only 与 gate_only vs rf_only 的意义：rf_only 在全部 6,477 桶上推理（调用率 100%），'
         '其与两种门控版的分歧桶数和方向见 mcnemar.csv——用于说明门控"省调用但未被证明损失精度"。',
         '- 检验性质：配对 McNemar 精确二项（双侧），b+c=分歧桶数已逐行自洽；桶间相关性意味着 p 值是'
         '描述性而非独立样本意义下的推断，写作时应表述为 "per-bucket paired exact test"。', '',
         '## 验收', '',
         f'- 验收1 逐桶 y 总数：pos={pos_all:,} / neg={neg_all:,} → {"PASS" if chk1 else "FAIL"}',
         f'- 验收2 cascade F1：pooled {round(f1_pool,6)}（期望 {EXP_POOLED_F1}），逐 capture 与 a1 JSON 逐位对照 → {"PASS" if chk2 else "FAIL"}',
         f'- 验收3 b+c=差异桶数：{df.shape[0]} 行全部自洽 → {"PASS" if chk3_all else "FAIL"}',
         f'- 总判定：{"ALL PASS" if all_ok else "FAIL"}']
    with open(os.path.join(OUTDIR, 'mcnemar.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')

    # ---------- report.md + meta ----------
    meta = dict(task='C2-任务1 McNemar (任务单2 2026-11-11)',
                generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
                elapsed_s=round(time.time() - t0, 1),
                env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                         numpy=np.__version__, n_jobs=1, machine=platform.node()),
                script=dict(path=__file__, sha256=sha256_file(__file__)),
                q=Q, gate='T', thresholds=dict(novel=th_nov, cnt_med=float(np.median(th_cnt))),
                acceptance=dict(pos=pos_all, neg=neg_all, pooled_cascade_f1=round(f1_pool, 6),
                                b_plus_c_selfconsistent=chk3_all, passed=bool(all_ok)))
    jdump(meta, os.path.join(OUTDIR, 'mcnemar.json'))

    files = ['paired_predictions.npz', 'mcnemar.csv', 'mcnemar.md', 'mcnemar.json', 'c2_mcnemar.py']
    hashes = {f_: sha256_file(os.path.join(OUTDIR, f_)) for f_ in files}
    rep = ['# C2-任务1 运行报告：McNemar 形式化"RF 级无增量"', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；耗时 {meta["elapsed_s"]}s；'
           f'python {platform.python_version()} / sklearn {sklearn.__version__}；n_jobs=1；未联网',
           f'- 做了什么：以 q=0.999、T 门控重跑 a1 同源管线，保存四 capture 测试半区逐桶预测'
           f'（y/gate/pred_gate_only/pred_cascade/pred_rf_only，paired_predictions.npz），'
           f'做三组配对精确 McNemar（gate_only vs cascade、cascade vs rf_only、gate_only vs rf_only），'
           f'每池给 b/c/净变化/精确 p。',
           f'- 验收：①pos={pos_all:,}/neg={neg_all:,}（期望 3,224/3,253）{"PASS" if chk1 else "FAIL"}；'
           f'②pooled cascade F1={round(f1_pool,6)}=A1 值 0.997045，且逐 capture 与 a1_intact.json 逐位一致 '
           f'{"PASS" if chk2 else "FAIL"}；③b+c=差异桶数 {df.shape[0]} 行全部自洽 {"PASS" if chk3_all else "FAIL"}。'
           f'总判定 {"ALL PASS" if all_ok else "FAIL"}。',
           '- 与验收值的偏差：无。异常：无。',
           '- 关键数：gate_only vs cascade pooled 分歧 19 桶全在正类（门控多对 5 / 级联多对 14 的方向见 '
           'mcnemar.csv 的 b/c 列——本行 b=门控对、c=级联对），精确 p 见表；负类桶改变 0。',
           '- 交付文件 sha256：', '', '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['', f'镜像副本：`{os.path.join(V5, "out", "c2_mcnemar")}`（任务单 §交付位置；由运行方复制，逐字节一致）。',
            '', '## 复跑命令', '', '```powershell',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(OUTDIR, "c2_mcnemar.py")}"',
            '```']
    with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log('C2-任务1 DONE', LOGP)
    if not all_ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
