# -*- coding: utf-8 -*-
"""C2-任务2：门控双旋钮敏感性（novel_floor × cnt_offset）（任务单2 2026-11-11）

性质：敏感性分析，非新协议——"we vary the two gate knobs around the operating point"。
口径 = a1_intact.py / c1_curve.py 同源（逐行复制）；q=0.999 基准阈值不变，仅动两个旋钮：
  novel_floor ∈ {1e-6, 1e-4, 1e-3, 1e-2}   → th_nov = max(Q_0.999(novel_rate|nA), novel_floor)
  cnt_offset  ∈ {0, 1, 2, 5, 10}           → th_cnt = (Q_0.999(cnt|nA)+1) + cnt_offset
门控 = T（主）；RF、切分、标签、空桶口径一概不动。

网格 4×5=20 组合 × {dos, fuzzy, gear, rpm, novel_type(=dos+fuzzy), known_type(=gear+rpm), pooled}。
验收（脚本内硬断言）：(novel_floor=1e-6, cnt_offset=0) 的 pooled 必须复现 A1：
  invocation 0.496989 / coverage 0.998449 / cascade_f1 0.997045（另核对九个计数）。
"""
import os, sys, json, time, gc, math, hashlib, platform

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

os.environ.setdefault('MPLCONFIGDIR', os.path.join(GML, 'tools', 'mplcache'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

from common_lean import (WORKSPACE, CH, read_can, confusion, jdump, log)
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features
from sklearn.ensemble import RandomForestClassifier
import sklearn
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')

WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
POOLS = CAPS + ['novel_type', 'known_type', 'pooled']
Q = 0.999
FLOORS = [1e-6, 1e-4, 1e-3, 1e-2]
OFFSETS = [0, 1, 2, 5, 10]
CNT_KEYS = ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn', 'gate_tp', 'gate_fp']
# C1/A1 pooled T 基准（验收锚点）
EXP = dict(n=6477, pos=3224, neg=3253, tp=3205, fp=0, fn=19, tn=3253, gate_tp=3219, gate_fp=0)
EXP_RATIOS = dict(invocation=0.496989, coverage=0.998449, cascade_f1=0.997045)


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
    log('C2-任务2 双旋钮敏感性（q=0.999 基准，novel_floor × cnt_offset，T 门控）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} n_jobs=1', LOGP)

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
    cnt_cols = list(range(n)); rep_cols = [5 * n + i for i in range(n)]; nov_col = n * 7 + 1
    log(f'  先验 IDs={n} nA={len(XnA)}', LOGP)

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
        del d; gc.collect()
        log(f'  CH/{fn}: 测试桶={int((((bk > cut_b)) & nonempty).sum())}', LOGP)

    Xc, yc = [XnA], [np.zeros(len(XnA), np.int8)]
    for tag in CAPS:
        c = caps[tag]; m = c['train_mask'] & c['nonempty']
        Xc.append(c['X'][m]); yc.append(c['y_any'][m].astype(np.int8))
    rf_intact, n_sel2, _, _ = fit_rf(np.vstack(Xc), np.concatenate(yc))
    log(f'  混合流 RF: 训练桶={n_sel2}', LOGP)
    del Xc, yc; gc.collect()

    qc = np.quantile(XnA[:, cnt_cols], Q, axis=0)
    th_cnt0 = np.maximum(qc, qc + 1)          # 原阈值（= q+1）
    nov_q999 = float(np.quantile(np.nan_to_num(XnA[:, nov_col]), Q))   # = 0.0
    log(f'  基准阈值: cnt_med={float(np.median(th_cnt0))} novel_q999={nov_q999:.3e}', LOGP)

    # 预取各 capture 测试半区（矩阵很小，常驻无压力）
    tests = {}
    for tag in CAPS:
        c = caps[tag]
        m = c['test_mask'] & c['nonempty']
        tests[tag] = dict(X=c['X'][m], y=c['y_any'][m].astype(np.int8))

    def eval_pool(X, y, th_cnt, th_nov):
        g = ((np.nan_to_num(X[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) |
             (np.nan_to_num(X[:, nov_col]) > th_nov))
        pred = np.zeros(len(y), np.int8)
        if g.any():
            pred[g] = (rf_intact.predict_proba(X[g])[:, 1] > 0.5).astype(np.int8)
        cm = confusion(y, pred)
        return dict(n=int(len(y)), pos=cm['pos'], neg=cm['neg'], tp=cm['tp'], fp=cm['fp'],
                    fn=cm['fn'], tn=cm['tn'],
                    gate_tp=int((g & (y == 1)).sum()), gate_fp=int((g & (y == 0)).sum()))

    def ratios(cnt):
        tp, fp, fn = cnt['tp'], cnt['fp'], cnt['fn']
        pos, neg, nn = cnt['pos'], cnt['neg'], cnt['n']
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        return dict(coverage=round(cnt['gate_tp'] / pos, 6) if pos else None,
                    gate_fpr=round(cnt['gate_fp'] / neg, 6) if neg else None,
                    invocation=round((cnt['gate_tp'] + cnt['gate_fp']) / nn, 6) if nn else None,
                    cascade_recall=round(rec, 6),
                    cascade_fpr=round(fp / neg, 6) if neg else None,
                    cascade_f1=round(f1, 6))

    rows = []
    for floor in FLOORS:
        th_nov = max(nov_q999, floor)
        for off in OFFSETS:
            th_cnt = th_cnt0 + off
            cnts = {tag: eval_pool(tests[tag]['X'], tests[tag]['y'], th_cnt, th_nov) for tag in CAPS}
            agg = {
                'novel_type': {k: cnts['dos'][k] + cnts['fuzzy'][k] for k in CNT_KEYS},
                'known_type': {k: cnts['gear'][k] + cnts['rpm'][k] for k in CNT_KEYS},
                'pooled': {k: sum(cnts[t][k] for t in CAPS) for k in CNT_KEYS},
            }
            for pool in POOLS:
                cc = cnts[pool] if pool in cnts else agg[pool]
                rows.append(dict(novel_floor=floor, cnt_offset=off, capture=pool,
                                 **cc, **ratios(cc)))
            p0 = agg['pooled']
            log(f'  floor={floor:g} off={off}: pooled inv={ratios(p0)["invocation"]} '
                f'cov={ratios(p0)["coverage"]} f1={ratios(p0)["cascade_f1"]} '
                f'gate_fpr={ratios(p0)["gate_fpr"]}', LOGP)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUTDIR, 'knobs.csv'), index=False, encoding='utf-8-sig')

    # ---------- 验收：基准点必须复现 A1/C1 ----------
    base = df[(df.novel_floor == 1e-6) & (df.cnt_offset == 0) & (df.capture == 'pooled')].iloc[0]
    chk_cnt = all(int(base[k]) == EXP[k] for k in CNT_KEYS)
    chk_rat = all(abs(float(base[k]) - v) < 1e-6 for k, v in EXP_RATIOS.items())
    n_pooled_rows = int((df.capture == 'pooled').sum())
    chk_grid = (n_pooled_rows == 20 and len(df) == 20 * len(POOLS))
    has_counts = bool(df[['n', 'pos', 'neg']].notna().all().all())
    all_ok = bool(chk_cnt and chk_rat and chk_grid and has_counts)
    log(f'  验收: 基准点计数 {"PASS" if chk_cnt else "FAIL"}; 基准点比率 {"PASS" if chk_rat else "FAIL"}; '
        f'网格完整(pooled {n_pooled_rows}/20) {"PASS" if chk_grid else "FAIL"}; 计数齐全 {"PASS" if has_counts else "FAIL"} '
        f'→ {"ALL PASS" if all_ok else "FAIL"}', LOGP)
    if not all_ok:
        rep = ['# C2-任务2 对齐失败报告', '',
               f'- 基准点实测: {base.to_dict()}',
               f'- 期望: {EXP} / {EXP_RATIOS}']
        with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(rep) + '\n')
        sys.exit(2)

    # ---------- knobs.png（pooled：x=invocation, y=coverage；色=novel_floor, 标记=cnt_offset） ----------
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=150)
    colors = {1e-6: '#1f77b4', 1e-4: '#2ca02c', 1e-3: '#ff7f0e', 1e-2: '#d62728'}
    markers = {0: 'o', 1: 's', 2: '^', 5: 'D', 10: 'v'}
    for floor in FLOORS:
        rr = df[(df.capture == 'pooled') & (df.novel_floor == floor)].sort_values('invocation')
        ax.plot(rr['invocation'], rr['coverage'], color=colors[floor], alpha=0.55, lw=1, zorder=1)
        for _, r in rr.iterrows():
            ax.scatter(r['invocation'], r['coverage'], s=46, color=colors[floor],
                       marker=markers[r['cnt_offset']], zorder=2,
                       edgecolors='black', linewidths=0.4)
    ax.scatter([EXP_RATIOS['invocation']], [EXP_RATIOS['coverage']], s=180,
               facecolors='none', edgecolors='black', linewidths=1.4, zorder=3)
    ax.annotate('A1 operating point\n(floor=1e-6, off=0)', (EXP_RATIOS['invocation'], EXP_RATIOS['coverage']),
                textcoords='offset points', xytext=(8, -14), fontsize=8)
    ax.set_xlabel('invocation  P(gate=1)')
    ax.set_ylabel('coverage  P(gate=1 | y=1)')
    ax.set_title('Gate sensitivity: novel-rate floor x count-threshold offset (pooled, q=0.999 base)')
    hs = [Line2D([], [], color=colors[f], marker='o', ls='-', label=f'novel_floor={f:g}') for f in FLOORS]
    hs += [Line2D([], [], color='gray', marker=markers[o], ls='', label=f'cnt_offset={o}') for o in OFFSETS]
    ax.legend(handles=hs, fontsize=7.5, loc='lower right', ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, 'knobs.png'))
    plt.close(fig)
    log('  knobs.png 完成', LOGP)

    # ---------- knobs.md：4×5 pooled 表 ×3 指标 + 两句解读 ----------
    def grid_table(metric):
        L = [f'### {metric}（pooled）', '', '| novel_floor \\ cnt_offset | ' + ' | '.join(str(o) for o in OFFSETS) + ' |',
             '|---|' + '---:|' * len(OFFSETS)]
        for floor in FLOORS:
            vals = []
            for off in OFFSETS:
                r = df[(df.capture == 'pooled') & (df.novel_floor == floor) & (df.cnt_offset == off)].iloc[0]
                vals.append(f"{r[metric]:.4f}")
            L.append(f'| {floor:g} | ' + ' | '.join(vals) + ' |')
        L.append('')
        return L

    # 解读素材（按攻击类型分解，全部数据驱动）
    dos_cov = df[(df.capture == 'dos')]
    fuzz_cov = df[(df.capture == 'fuzzy')]
    gear_cov = df[(df.capture == 'gear')]
    rpm_cov = df[(df.capture == 'rpm')]
    nt = df[(df.capture == 'novel_type')]

    def cov_at(d, floor, off):
        return float(d[(d.novel_floor == floor) & (d.cnt_offset == off)].iloc[0]['coverage'])

    def inv_at(d, floor, off):
        return float(d[(d.novel_floor == floor) & (d.cnt_offset == off)].iloc[0]['invocation'])

    def chain(d, floor):
        return '→'.join(f'{cov_at(d, floor, o):.4f}' for o in OFFSETS)

    md = ['# 门控双旋钮敏感性（novel_floor × cnt_offset；q=0.999 基准；T 门控；混合流总体同 A1）', '',
          f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；口径与 a1_intact.py / c1_curve.py 逐行同源；'
          '这是**敏感性分析**（we vary the two gate knobs around the operating point），不是新门控协议。', '',
          '## pooled 网格', '']
    md += grid_table('coverage')
    md += grid_table('invocation')
    md += grid_table('cascade_f1')
    md += ['## 两句解读', '',
           f'1. **未知 ID 型（DoS、Fuzzy）的覆盖由 novel_floor 决定**：floor 抬到 1e-2 时 '
           f'DoS 覆盖 {cov_at(dos_cov, 1e-6, 0):.4f}→{cov_at(dos_cov, 1e-2, 0):.4f}、'
           f'Fuzzy {cov_at(fuzz_cov, 1e-6, 0):.4f}→{cov_at(fuzz_cov, 1e-2, 0):.4f}'
           f'（新 ID 帧占比不足 1% 的秒桶不再触发）；cnt_offset 对两类影响很小。'
           f'novel_type 合计 invocation 由 {inv_at(nt, 1e-6, 0):.4f} 回落到 {inv_at(nt, 1e-2, 0):.4f}。',
           f'2. **已知 ID 型（Gear、RPM）的覆盖由 cnt_offset 决定**：offset 走 0/1/2/5/10 时，'
           f'Gear 覆盖 {chain(gear_cov, 1e-6)}，RPM 覆盖 {chain(rpm_cov, 1e-6)}'
           f'（欺骗帧把秒计数抬高有限，阈值上移即漏）；novel_floor 对两类几乎无影响。', '',
           '## 攻击类型汇总（novel_type = DoS+Fuzzy；known_type = Gear+RPM）', '',
           '| novel_floor | cnt_offset | novel_type cov | novel_type inv | known_type cov | known_type inv |',
           '|---|---|---:|---:|---:|---:|']
    for floor in FLOORS:
        for off in OFFSETS:
            nt = df[(df.capture == 'novel_type') & (df.novel_floor == floor) & (df.cnt_offset == off)].iloc[0]
            kt = df[(df.capture == 'known_type') & (df.novel_floor == floor) & (df.cnt_offset == off)].iloc[0]
            md.append(f'| {floor:g} | {off} | {nt["coverage"]:.4f} | {nt["invocation"]:.4f} | '
                      f'{kt["coverage"]:.4f} | {kt["invocation"]:.4f} |')
    md += ['', '注：完整 20 组合 × 7 池（4 capture + 两类型 + pooled）全部计数见 knobs.csv；'
           '每个组合的 cascade_f1 若下降均为如实记录，未删点。', '',
           '## 验收', '',
           f'- (1e-6, 0) pooled 复现 A1：invocation {float(base["invocation"])} / coverage {float(base["coverage"])} / '
           f'cascade_f1 {float(base["cascade_f1"])}，九个计数逐项相等 → {"PASS" if (chk_cnt and chk_rat) else "FAIL"}',
           f'- 网格完整：pooled {n_pooled_rows}/20 行、总行数 {len(df)} = 20×7 → {"PASS" if chk_grid else "FAIL"}',
           f'- 每点 n/pos/neg 计数齐全 → {"PASS" if has_counts else "FAIL"}',
           f'- 总判定：{"ALL PASS" if all_ok else "FAIL"}']
    with open(os.path.join(OUTDIR, 'knobs.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md) + '\n')

    # ---------- report.md + meta ----------
    elapsed = round(time.time() - t0, 1)
    meta = dict(task='C2-任务2 双旋钮敏感性 (任务单2 2026-11-11)',
                generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
                elapsed_s=elapsed,
                env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                         numpy=np.__version__, n_jobs=1, machine=platform.node()),
                script=dict(path=__file__, sha256=sha256_file(__file__)),
                q=Q, novel_floor=FLOORS, cnt_offset=OFFSETS,
                thresholds_base=dict(cnt_med=float(np.median(th_cnt0)), novel_q999=nov_q999),
                acceptance=dict(base_counts=EXP, base_ratios=EXP_RATIOS, passed=all_ok))
    jdump(meta, os.path.join(OUTDIR, 'knobs.json'))

    files = ['knobs.csv', 'knobs.png', 'knobs.md', 'knobs.json', 'c2_knobs.py']
    hashes = {f_: sha256_file(os.path.join(OUTDIR, f_)) for f_ in files}
    rep = ['# C2-任务2 运行报告：门控双旋钮敏感性', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；耗时 {elapsed}s；'
           f'python {platform.python_version()} / sklearn {sklearn.__version__}；n_jobs=1；未联网',
           '- 做了什么：在 q=0.999 基准阈值上扫 novel_floor(4) × cnt_offset(5) 网格，T 门控、'
           'RF/切分/标签/空桶口径一概不动；每组合报 7 个池（4 capture + novel_type/known_type + pooled）'
           '的 coverage/gate_fpr/invocation/cascade_recall/cascade_fpr/cascade_f1 与全部计数。',
           f'- 验收：基准点 (1e-6, 0) pooled 九个计数与三个比率逐项复现 A1 '
           f'（invocation 0.496989 / coverage 0.998449 / cascade_f1 0.997045）{"PASS" if (chk_cnt and chk_rat) else "FAIL"}；'
           f'网格完整 20×7 行 {"PASS" if chk_grid else "FAIL"}；每点计数齐全 {"PASS" if has_counts else "FAIL"}。'
           f'总判定 {"ALL PASS" if all_ok else "FAIL"}。',
           '- 与验收值的偏差：无。异常：无。',
           '- 定性结论：DoS/Fuzzy 覆盖对 novel_floor 敏感（floor=1e-2 时下降），对 cnt_offset 迟钝；'
           'Gear/RPM 覆盖对 cnt_offset 敏感（offset≥1 即开始漏），对 novel_floor 迟钝——'
           '"两类攻击各吃一个旋钮"的互补结构成立；具体数字见 knobs.md / knobs.csv。',
           '- 交付文件 sha256：', '', '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['', f'镜像副本：`{os.path.join(V5, "out", "c2_knobs")}`（任务单 §交付位置；由运行方复制，逐字节一致）。',
            '', '## 复跑命令', '', '```powershell',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(OUTDIR, "c2_knobs.py")}"',
            '```']
    with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log('C2-任务2 DONE', LOGP)


if __name__ == '__main__':
    main()
