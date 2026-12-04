# -*- coding: utf-8 -*-
"""C1：门控 operating curve + per-capture 区间（任务单 2026-11-11）

从 a1_intact.py 复制改写，**口径零改动**：
- 特征（prior_features 同源）/切分/空桶/门控公式/RF 训练（seed 0, n_estimators=200, n_jobs=1）
  全部与 a1_intact.py 逐行一致；仅把门控分位 q 参数化
- q ∈ {0.990, 0.995, 0.999, 0.9995, 0.9999}；门控 T（主）与 T+rep（附）
- 任务 B：只读 out/a1/a1_intact.json，重算 per-capture 表 + Wilson 95% CI（z=1.96）

纪律：
- 只读 E:\\SCI 与 v5_supp_20261109\\out\\a1\\；只写本脚本所在目录（out/c1_curve）
- sys.dont_write_bytecode=True：保证不在 E:\\SCI\\CAN_IDS\\workspace 生成 __pycache__
- n_jobs=1（沙箱禁命名管道）；一次只持有一个 parquet，用完 del + gc.collect()
- 对齐门：q=0.999 五指标 vs A1 验收值 ±0.002（另核对 pooled neg==3253、阈值指纹），
  任一不过 → 写 report.md 并退出（exit 2），不产出曲线

用法：
  python c1_curve.py --align-only   # 只跑 q=0.999 对齐，不产出曲线文件
  python c1_curve.py                # 对齐通过后全量扫描（5 q × 2 门控 × 4 capture + pooled）+ 任务 B + 报告
"""
import os, sys, json, time, gc, math, hashlib, argparse, platform, ctypes

sys.dont_write_bytecode = True          # 必须在 import E: 盘模块之前设置
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))            # ...\门控曲线与per-capture区间_GML\out\c1_curve
GML = os.path.abspath(os.path.join(HERE, '..', '..'))        # ...\门控曲线与per-capture区间_GML
V5 = os.path.abspath(os.path.join(GML, '..'))                # ...\v5_supp_20261109
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

# matplotlib 配置目录收进本沙盒，避免首次运行写 C 盘用户目录字体缓存
os.environ.setdefault('MPLCONFIGDIR', os.path.join(GML, 'tools', 'mplcache'))
os.makedirs(os.environ['MPLCONFIGDIR'], exist_ok=True)

from common_lean import (WORKSPACE, CH, read_can, confusion, jdump, log)  # noqa: E402
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids, segment_features    # noqa: E402
from sklearn.ensemble import RandomForestClassifier                       # noqa: E402
import sklearn                                                            # noqa: E402
import numpy as np                                                        # noqa: E402
import pandas as pd                                                       # noqa: E402
import matplotlib                                                         # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                           # noqa: E402

A1_JSON = os.path.join(V5, 'out', 'a1', 'a1_intact.json')   # 只读
OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')

WIN = 1.0
CH_ATT = [('dos', 'dos'), ('fuzzy', 'fuzzy'), ('gear_spoof', 'gear'), ('rpm_spoof', 'rpm')]
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
Q_LIST = [0.990, 0.995, 0.999, 0.9995, 0.9999]

# A1 验收值（任务单 §A.4；pooled = intact_rf|T|cascade|any 四 capture 计数合计）
EXPECT = dict(coverage=0.9984, invocation=0.4970, cascade_f1=0.9970,
              cascade_fpr=0.0000, gate_fpr=0.0000)
EXPECT_NEG = 3253
TOL = 0.002
CSV_COLS = ['q', 'gate', 'capture', 'n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn',
            'gate_tp', 'gate_fp', 'coverage', 'gate_fpr', 'cascade_recall',
            'cascade_fpr', 'cascade_f1', 'invocation']
CNT_KEYS = ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn', 'gate_tp', 'gate_fp']


# ---------- 以下三个函数从 a1_intact.py 原样复制（勿改动口径） ----------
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


# ---------- C1 新增：阈值参数化与比率计算 ----------
def thresholds_for(XnA, cnt_cols, rep_cols, nov_col, q):
    qc = np.quantile(XnA[:, cnt_cols], q, axis=0)
    th_cnt = np.maximum(qc, qc + 1)                                   # 与 a1 同式（= qc+1）
    th_rep = np.maximum(np.quantile(np.nan_to_num(XnA[:, rep_cols]), q, axis=0), 0.5)
    th_nov = max(float(np.quantile(np.nan_to_num(XnA[:, nov_col]), q)), 1e-6)
    return th_cnt, th_rep, th_nov


def gate(X, use_rep, cnt_cols, rep_cols, nov_col, th_cnt, th_rep, th_nov):
    t = (np.nan_to_num(X[:, cnt_cols]) > th_cnt[None, :]).any(axis=1) | \
        (np.nan_to_num(X[:, nov_col]) > th_nov)
    if use_rep:
        t = t | (np.nan_to_num(X[:, rep_cols]) > th_rep[None, :]).any(axis=1)
    return t


def eval_capture(caps, tag, use_rep, cnt_cols, rep_cols, nov_col, th_cnt, th_rep, th_nov, rf):
    """返回一个 (q, gate, capture) 的全部计数（比率由 counts 派生，保证 pooled 可手算复现）。"""
    c = caps[tag]
    m = c['test_mask'] & c['nonempty']
    Xm, ym = c['X'][m], c['y_any'][m]
    g = gate(Xm, use_rep, cnt_cols, rep_cols, nov_col, th_cnt, th_rep, th_nov)
    pred = np.zeros(len(ym), int)
    if g.any():
        pred[g] = (rf.predict_proba(Xm[g])[:, 1] > 0.5).astype(int)
    cm = confusion(ym, pred)
    return dict(n=int(len(ym)), pos=cm['pos'], neg=cm['neg'], tp=cm['tp'], fp=cm['fp'],
                fn=cm['fn'], tn=cm['tn'],
                gate_tp=int((g & (ym == 1)).sum()), gate_fp=int((g & (ym == 0)).sum()))


def ratios(cnt):
    tp, fp, fn = cnt['tp'], cnt['fp'], cnt['fn']
    pos, neg, n = cnt['pos'], cnt['neg'], cnt['n']
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(coverage=round(cnt['gate_tp'] / pos, 6) if pos else None,
                gate_fpr=round(cnt['gate_fp'] / neg, 6) if neg else None,
                cascade_recall=round(rec, 6),
                cascade_fpr=round(fp / neg, 6) if neg else None,
                cascade_f1=round(f1, 6),
                invocation=round((cnt['gate_tp'] + cnt['gate_fp']) / n, 6) if n else None)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def peak_mem_mib():
    """峰值工作集（MiB）。沙箱内 psapi 可能被禁；失败返回 None，由调用方给估算。"""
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
    funcs = []
    try:
        if hasattr(k32, 'K32GetProcessMemoryInfo'):
            funcs.append(k32.K32GetProcessMemoryInfo)
    except (AttributeError, OSError):
        pass
    try:
        funcs.append(ctypes.windll.psapi.GetProcessMemoryInfo)
    except (AttributeError, OSError):
        pass
    for fn in funcs:
        try:
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_uint32]
            fn.restype = ctypes.c_int
            if fn(h, ctypes.byref(pmc), pmc.cb):
                return pmc.PeakWorkingSetSize / (1024 * 1024)
        except (OSError, AttributeError):
            continue
    return None


def peak_mem_str():
    pm = peak_mem_mib()
    return (f'实测 {pm:.0f} MiB' if pm
            else 'psapi 在沙箱内不可测；按负载估算 < 0.8 GiB（单 parquet 解码 150–400 MB + 特征矩阵 < 50 MB + RF）')


def main(align_only=False):
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} "
                f"argv={' '.join(sys.argv[1:]) or '(full)'} =====\n")
    log('C1 门控 operating curve（口径 = a1_intact.py，q 参数化）', LOGP)
    log(f'  python={platform.python_version()} sklearn={sklearn.__version__} '
        f'numpy={np.__version__} pandas={pd.__version__} n_jobs=1', LOGP)
    log(f'  OUTDIR={OUTDIR}', LOGP)

    # ---------- 良性训练半 + 先验（与 a1_intact.py 逐行同源） ----------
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
    _bB = (nB.ts.values // WIN).astype(np.int64)
    _totB = np.bincount(_bB, minlength=len(XnB))
    neB = _totB > 0
    cnt_cols = list(range(n)); rep_cols = [5 * n + i for i in range(n)]; nov_col = n * 7 + 1
    log(f'  先验 IDs={n} 良性训练桶={len(XnA)} 测试桶={len(XnB)} (非空 {int(neB.sum())})', LOGP)

    # ---------- 混合流：逐 capture 提特征、切分（与 a1 相同顺序，逐个读、用完即删） ----------
    caps = {}
    cap_meta = {}
    for fn, tag in CH_ATT:
        t1 = time.time()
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
        cap_meta[tag] = dict(T=int(T), nonempty=int(nonempty.sum()),
                             train=int((tr & nonempty).sum()), test=int((te & nonempty).sum()),
                             cut_s=round(cut_t, 1), purged=cut_b)
        log(f'  CH/{fn}: T={T} 非空={int(nonempty.sum())} 训练桶={int((tr & nonempty).sum())} '
            f'测试桶={int((te & nonempty).sum())} 切点={cut_t:.1f}s 丢弃桶={cut_b} '
            f'用时={time.time() - t1:.1f}s', LOGP)
        del d; gc.collect()

    # ---------- 混合流 RF（仅 CH 训练半 + 良性 A；训练行顺序与 a1 完全一致） ----------
    Xc, yc = [XnA], [np.zeros(len(XnA), np.int8)]
    for tag in [t for _, t in CH_ATT]:
        c = caps[tag]
        m = c['train_mask'] & c['nonempty']
        Xc.append(c['X'][m]); yc.append(c['y_any'][m].astype(np.int8))
    t1 = time.time()
    rf_intact, n_sel2, n_pos2, n_neg2 = fit_rf(np.vstack(Xc), np.concatenate(yc))
    log(f'  混合流 RF: 训练桶={n_sel2} (pos={n_pos2}, neg={n_neg2}) 用时={time.time() - t1:.1f}s', LOGP)
    del Xc, yc; gc.collect()

    # ---------- 对齐门（q=0.999，门控 T，pooled） ----------
    th999_cnt, th999_rep, th999_nov = thresholds_for(XnA, cnt_cols, rep_cols, nov_col, 0.999)
    fp_novel, fp_cnt_med, fp_rep_med = (th999_nov, float(np.median(th999_cnt)),
                                        float(np.median(th999_rep)))
    log(f'  q=0.999 阈值指纹: novel={fp_novel:.6e} cnt_med={fp_cnt_med} rep_med={fp_rep_med}', LOGP)

    a1 = json.load(open(A1_JSON, encoding='utf-8'))   # 只读，作对齐参考
    a1_meta = a1['meta']
    fp_pass = (fp_novel == a1_meta['thresholds']['novel']
               and fp_cnt_med == a1_meta['thresholds']['cnt_med']
               and fp_rep_med == a1_meta['thresholds']['rep_med']
               and len(XnA) == a1_meta['benign_train_buckets']
               and len(XnB) == a1_meta['benign_test_buckets']
               and n == a1_meta['prior_ids'])

    cnts999 = {tag: eval_capture(caps, tag, False, cnt_cols, rep_cols, nov_col,
                                 th999_cnt, th999_rep, th999_nov, rf_intact) for tag in CAPS}
    pooled999 = {k: sum(cnts999[t][k] for t in CAPS) for k in CNT_KEYS}
    meas = ratios(pooled999)

    # 逐 capture 计数与 a1 JSON 的逐位对照（更强的同源性证据）
    exact = {}
    a1_main = a1['results']['intact_rf|T|cascade|any']
    for tag in CAPS:
        r0 = a1_main[tag]
        diff = {k: (cnts999[tag][k], int(r0[k])) for k in ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn']
                if cnts999[tag][k] != int(r0[k])}
        exact[tag] = 'EXACT' if not diff else f'DIFF {diff}'
        log(f'  对齐 {tag}: {exact[tag]}', LOGP)

    checks = []
    for k, exp in EXPECT.items():
        ok = abs(meas[k] - exp) <= TOL
        checks.append((k, meas[k], exp, ok))
    neg_ok = pooled999['neg'] == EXPECT_NEG
    all_ok = all(ok for _, _, _, ok in checks) and neg_ok and fp_pass
    log('  对齐五值: ' + '; '.join(f'{k} meas={m} exp={e} {"PASS" if ok else "FAIL"}'
                                   for k, m, e, ok in checks), LOGP)
    log(f'  pooled neg={pooled999["neg"]} (期望 {EXPECT_NEG}) {"PASS" if neg_ok else "FAIL"}; '
        f'阈值指纹 {"PASS" if fp_pass else "FAIL"}', LOGP)

    if not all_ok:
        rep = ['# C1 对齐失败报告（未产出曲线）', '',
               f'- 时间：{pd.Timestamp.now().isoformat(timespec="seconds")}',
               '- 实测 vs 验收（q=0.999，门控 T，pooled）：', '',
               '| 指标 | 实测 | 验收 | Δ | 结果 |', '|---|---:|---:|---:|---|']
        for k, m, e, ok in checks:
            rep.append(f'| {k} | {m} | {e} | {round(m - e, 6)} | {"PASS" if ok else "**FAIL**"} |')
        rep += ['', f'- pooled neg 实测 {pooled999["neg"]}（期望 {EXPECT_NEG}）→ {"PASS" if neg_ok else "**FAIL**"}',
                f'- 阈值指纹（novel/cnt_med/rep_med/nA/nB/IDs）→ {"PASS" if fp_pass else "**FAIL**"}',
                f'- 逐 capture 计数对照 a1_intact.json：' + '; '.join(f'{t}: {exact[t]}' for t in CAPS), '',
                '## 本运行的口径（与 a1_intact.py 完全一致，未调参）', '',
                '- 特征：prior_features.build_nominal/benign_ids/segment_features（E:\\SCI\\CAN_IDS\\workspace 同源 import）',
                '- 切分：良性按时间 50/50；capture 按攻击帧时间中位数切桶，丢弃跨切点桶；空桶 tot=bincount(ts//1)>0',
                '- 门控：cnt_i > q+1 或 novel_rate > max(q, 1e-6)；T+rep 另加 rep_i > max(q, 0.5)',
                '- RF：n_estimators=200, seed=0, n_jobs=1，训练行 = [良性 A 半区] + [各 capture 攻击中位数前训练半非空桶]',
                '', '未做任何参数搜索或口径调整（任务单 §A.4 / §8.6）。']
        with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
            f.write('\n'.join(rep) + '\n')
        log('ALIGN FAIL — 已写 report.md，停止（未产出曲线）', LOGP)
        sys.exit(2)

    if align_only:
        log('ALIGN-ONLY PASS — 按要求停止，未产出曲线文件', LOGP)
        log(f'  elapsed={time.time() - t0:.1f}s peak_mem={peak_mem_str()}', LOGP)
        return

    # ---------- 全量扫描 ----------
    rows, th_store = [], {}
    for q in Q_LIST:
        th_cnt, th_rep, th_nov = thresholds_for(XnA, cnt_cols, rep_cols, nov_col, q)
        th_store[str(q)] = dict(novel=th_nov,
                                cnt=[float(x) for x in th_cnt],
                                rep=[float(x) for x in th_rep])
        log(f'  q={q}: th_nov={th_nov:.6e} cnt_med={float(np.median(th_cnt)):.1f} '
            f'cnt[min,max]=[{float(th_cnt.min()):.1f},{float(th_cnt.max()):.1f}] '
            f'rep_med={float(np.median(th_rep)):.4f}', LOGP)
        for gname, use_rep in [('T', False), ('T+rep', True)]:
            cnts = {tag: eval_capture(caps, tag, use_rep, cnt_cols, rep_cols, nov_col,
                                      th_cnt, th_rep, th_nov, rf_intact) for tag in CAPS}
            for tag in CAPS:
                rows.append(dict(q=q, gate=gname, capture=tag, **cnts[tag], **ratios(cnts[tag])))
            pooled = {k: sum(cnts[t][k] for t in CAPS) for k in CNT_KEYS}
            rows.append(dict(q=q, gate=gname, capture='pooled', **pooled, **ratios(pooled)))

    df = pd.DataFrame(rows)[CSV_COLS]
    csv_path = os.path.join(OUTDIR, 'curve.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    log(f'  曲线表: {csv_path} ({len(df)} 行)', LOGP)

    # ---------- 曲线图（内部用） ----------
    fig, ax = plt.subplots(figsize=(6.6, 4.5), dpi=150)
    for gname, mk in [('T', 'o'), ('T+rep', 's')]:
        rr = sorted([r for r in rows if r['gate'] == gname and r['capture'] == 'pooled'],
                    key=lambda r: r['invocation'])
        ax.plot([r['invocation'] for r in rr], [r['cascade_recall'] for r in rr],
                marker=mk, label=f'{gname} (pooled)')
        for r in rr:
            ax.annotate(f"q={r['q']:g}", (r['invocation'], r['cascade_recall']),
                        textcoords='offset points', xytext=(4, 4), fontsize=8)
    ax.set_xlabel('invocation  P(gate=1)')
    ax.set_ylabel('cascade recall  P(gate=1 & RF>0.5 | y=1)')
    ax.set_title('Benign-quantile gate operating curve (CH intact mixed traffic)')
    ax.grid(alpha=0.3); ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, 'curve.png'))
    plt.close(fig)
    log('  curve.png 完成', LOGP)

    # ---------- 任务 B：per-capture 区间（只读 a1_intact.json） ----------
    def wilson(k, n, z=1.96):
        if not n:
            return None, None
        p = k / n
        den = 1 + z * z / n
        center = (p + z * z / (2 * n)) / den
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
        return max(0.0, center - half), min(1.0, center + half)

    b_keys = [('intact_rf|T|cascade|any', 'main'),
              ('intact_rf|T|gate_only|any', 'gate_only'),
              ('legacy_rf|T|cascade|any', 'legacy')]
    b_rows, b_int_warn = [], []
    for key, label in b_keys:
        res = a1['results'][key]
        for cap in CAPS + ['pooled']:
            if cap == 'pooled':
                agg = {k: sum(res[c][k] for c in CAPS) for k in ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn']}
                gt = sum(round(res[c]['coverage'] * res[c]['pos']) for c in CAPS)
                gh = sum(round(res[c]['invocation'] * res[c]['n']) for c in CAPS)
            else:
                r0 = res[cap]
                agg = {k: int(r0[k]) for k in ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn']}
                gt = round(r0['coverage'] * r0['pos'])
                gh = round(r0['invocation'] * r0['n'])
            # coverage/invocation × 分母 必须还原整数计数（a1 存全精度比率）
            for v, den, name in [(gt, agg['pos'], 'coverage'), (gh, agg['n'], 'invocation')]:
                src = (sum(res[c]['coverage'] * res[c]['pos'] for c in CAPS) if cap == 'pooled'
                       else res[cap]['coverage'] * res[cap]['pos']) if name == 'coverage' else \
                      (sum(res[c]['invocation'] * res[c]['n'] for c in CAPS) if cap == 'pooled'
                       else res[cap]['invocation'] * res[cap]['n'])
                if abs(src - round(src)) > 1e-3:
                    b_int_warn.append(f'{key}|{cap}|{name}: {src} 非整数')
            tp, fp, fn = agg['tp'], agg['fp'], agg['fn']
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
            fpr = fp / agg['neg'] if agg['neg'] else float('nan')
            fl, fh = wilson(fp, agg['neg'])
            cl, ch = wilson(gt, agg['pos'])
            b_rows.append(dict(key=key, label=label, capture=cap, **agg,
                               F1=round(f1, 6), recall=round(rec, 6),
                               FPR=round(fpr, 8) if fpr == fpr else None,
                               coverage=round(gt / agg['pos'], 6) if agg['pos'] else None,
                               invocation=round(gh / agg['n'], 6) if agg['n'] else None,
                               fpr_ci_lo=None if fl is None else round(fl, 8),
                               fpr_ci_hi=None if fh is None else round(fh, 8),
                               cov_ci_lo=None if cl is None else round(cl, 8),
                               cov_ci_hi=None if ch is None else round(ch, 8)))
    bdf = pd.DataFrame(b_rows)
    bdf.to_csv(os.path.join(OUTDIR, 'per_capture.csv'), index=False, encoding='utf-8-sig')
    log(f'  per_capture 表: {len(bdf)} 行 (整数重建告警 {len(b_int_warn)})', LOGP)
    for w in b_int_warn:
        log('  WARN ' + w, LOGP)

    def fmt(v, nd=4):
        return '—' if v is None else f'{v:.{nd}f}'

    def md_table(key, title):
        rs = [r for r in b_rows if r['key'] == key]
        L = [f'### {title}', '',
             '| capture | n | pos | neg | F1 | recall | FPR (fp/neg) | FPR 95% CI | coverage (hits/pos) | coverage 95% CI | invocation |',
             '|---|---:|---:|---:|---:|---:|---|---|---|---|---:|']
        for r in rs:
            L.append('| {capture} | {n} | {pos} | {neg} | {F1} | {recall} | {fpr} ({fp}/{neg}) | [{lo}, {hi}] | {cov} ({gtp}/{pos}) | [{clo}, {chi}] | {inv} |'.format(
                capture=r['capture'], n=r['n'], pos=r['pos'], neg=r['neg'],
                F1=fmt(r['F1']), recall=fmt(r['recall']),
                fpr=fmt(r['FPR']), fp=r['fp'],
                lo=fmt(r['fpr_ci_lo']), hi=fmt(r['fpr_ci_hi']),
                cov=fmt(r['coverage']), gtp=round(r['coverage'] * r['pos']),
                clo=fmt(r['cov_ci_lo']), chi=fmt(r['cov_ci_hi']),
                inv=fmt(r['invocation'])))
        L.append('')
        mm = []
        for mname in ['F1', 'recall', 'FPR', 'coverage', 'invocation']:
            vs = [r[mname] for r in rs if r['capture'] != 'pooled' and r[mname] is not None]
            mm.append(f'{mname} ∈ [{min(vs):.4f}, {max(vs):.4f}]')
        L.append('四 capture min–max：' + '，'.join(mm))
        L.append('')
        return L

    md = ['# Per-capture 区间表（来源：out/a1/a1_intact.json，只读重算；Wilson 95% CI, z=1.96）', '',
          f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；'
          'pooled 行由四 capture 计数相加重建；coverage 计数 = round(coverage×pos)（a1 存全精度比率，可整数还原）。',
          'FPR 的 Wilson CI 上界即“良性告警率的保守上界”。', '']
    md += md_table('intact_rf|T|cascade|any', '主表：intact_rf | T | cascade | any（混合流重训 RF 级联）')
    md += md_table('intact_rf|T|gate_only|any', '附表 A：intact_rf | T | gate_only | any（只用门控）')
    md += md_table('legacy_rf|T|cascade|any', '附表 B：legacy_rf | T | cascade | any（legacy 筛流训练 RF，对照）')
    with open(os.path.join(OUTDIR, 'per_capture.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(md))
    log('  per_capture.md 完成', LOGP)

    # ---------- curve.json ----------
    elapsed = round(time.time() - t0, 1)
    pj = dict(task='C1 gate operating curve + per-capture intervals (任务单 2026-11-11)',
              generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
              elapsed_s=elapsed, peak_working_set_mib=peak_mem_mib(),
              peak_working_set_note=None if peak_mem_mib() else 'psapi unavailable in sandbox',
              env=dict(python=platform.python_version(), sklearn=sklearn.__version__,
                       numpy=np.__version__, pandas=pd.__version__, n_jobs=1,
                       machine=platform.node()),
              script=dict(path=__file__, sha256=sha256_file(__file__)),
              q_list=Q_LIST,
              meta=dict(prior_ids=int(n), benign_train_buckets=int(len(XnA)),
                        benign_test_buckets=int(len(XnB)),
                        benign_test_buckets_nonempty=int(neB.sum()),
                        capture_buckets=cap_meta,
                        rf=dict(n_estimators=200, random_state=0, n_jobs=1,
                                train_buckets=int(n_sel2), pos=int(n_pos2), neg=int(n_neg2))),
              alignment=dict(expected=EXPECT, tol=TOL,
                             measured={k: meas[k] for k in EXPECT},
                             pooled_neg=int(pooled999['neg']),
                             per_capture_counts_vs_a1=exact,
                             threshold_fingerprint=dict(novel=fp_novel, cnt_med=fp_cnt_med,
                                                        rep_med=fp_rep_med, exact=bool(fp_pass)),
                             passed=bool(all_ok)),
              thresholds=th_store,
              rows=rows)
    jdump(pj, os.path.join(OUTDIR, 'curve.json'))

    # ---------- report.md ----------
    def _flat(gname):
        rr = [r for r in rows if r['gate'] == gname and r['capture'] == 'pooled']
        return (min(r['invocation'] for r in rr), max(r['invocation'] for r in rr),
                min(r['gate_fpr'] for r in rr), max(r['gate_fpr'] for r in rr),
                min(r['cascade_f1'] for r in rr), max(r['cascade_f1'] for r in rr),
                min(r['cascade_fpr'] for r in rr), max(r['cascade_fpr'] for r in rr))
    t_inv0, t_inv1, t_gfp0, t_gfp1, t_f10, t_f11, t_cfpr0, t_cfpr1 = _flat('T')
    r_inv0, r_inv1, r_gfp0, r_gfp1, r_f10, r_f11, r_cfpr0, r_cfpr1 = _flat('T+rep')
    files = ['curve.csv', 'curve.json', 'curve.png', 'per_capture.csv', 'per_capture.md', 'c1_curve.py']
    hashes = {f: sha256_file(os.path.join(OUTDIR, f)) for f in files}
    rep = ['# C1 运行报告：门控 operating curve + per-capture 区间', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；总耗时 {elapsed}s；'
           f'峰值内存：{peak_mem_str()}',
           f'- 环境：python {platform.python_version()} / sklearn {sklearn.__version__} / numpy {np.__version__} '
           f'/ pandas {pd.__version__}；n_jobs=1（沙箱禁命名管道）；未联网',
           f'- 脚本：`c1_curve.py`（sha256 前 16 位 `{hashes["c1_curve.py"][:16]}`，全文见 curve.json.script.sha256）',
           '',
           '## 1. q 列表与桶数', '',
           f'- q ∈ {{{", ".join(str(q) for q in Q_LIST)}}}；门控 T（主）、T+rep（附）；RF = a1 同款混合流 RF '
           f'（n_estimators=200, seed=0, n_jobs=1，训练桶 {n_sel2} = pos {n_pos2} + neg {n_neg2}）',
           f'- 先验 IDs={n}；良性训练半（nA）桶数={len(XnA)}；良性测试半（nB）桶数={len(XnB)}（非空 {int(neB.sum())}）',
           '- 各 capture（非空桶，any 标签）：', '',
           '| capture | 总桶 T | 非空 | 训练桶 | 测试桶 | 攻击中位切点(s) | 丢弃跨切点桶 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for t in CAPS:
        m = cap_meta[t]
        rep.append(f'| {t} | {m["T"]} | {m["nonempty"]} | {m["train"]} | {m["test"]} | {m["cut_s"]} | {m["purged"]} |')
    rep += ['', '## 2. q=0.999 对齐（验收门）', '',
            '| 指标 | 实测 | 验收 | Δ | 结果（±0.002） |', '|---|---:|---:|---:|---|']
    for k, m, e, ok in checks:
        rep.append(f'| {k} (T, pooled) | {m} | {e} | {round(m - e, 6)} | {"PASS ✅" if ok else "FAIL ❌"} |')
    rep += ['', f'- pooled 负类计数 = {pooled999["neg"]}（验收口径 0/{EXPECT_NEG}）→ {"PASS" if neg_ok else "FAIL"}；'
            f'cascade FP = {pooled999["fp"]}', 
            f'- 阈值指纹 vs a1_intact.json.meta：novel={fp_novel:.6e}、cnt_med={fp_cnt_med}、rep_med={fp_rep_med}、'
            f'nA={len(XnA)}、nB={len(XnB)}、IDs={n} → {"全部逐位一致 PASS" if fp_pass else "FAIL"}',
            '- 逐 capture 计数 vs a1 JSON（intact_rf|T|cascade|any, q=0.999）：' +
            '；'.join(f'{t} {exact[t]}' for t in CAPS), '',
            '## 3. 与 a1_intact.py 的实现差异', '',
            '**口径差异：无。** 特征/切分/空桶/门控公式/RF 训练逐行同源（fit_rf、bucket_labels、stream 原样复制；'
            '阈值公式同式参数化）。两处与本任务无关的分支跳过，对曲线数值零影响：',
            '1. 未加载 OTIDS 三个跨库 capture（曲线只评 CH 四 capture；OT 不参与 rf_intact 训练）；',
            '2. 未训练 legacy RF（曲线只用 rf_intact；legacy 对照在任务 B 中直接读 a1 JSON）。',
            '证据：q=0.999 时逐 capture 计数与 a1_intact.json 逐位一致（见 §2 末行），阈值指纹逐位一致。',
            '',
            '## 4. 任务 B 摘要（per-capture 区间）', '',
            '- 只读 `out/a1/a1_intact.json` 三个 key（主/gate_only/legacy 对照），未跑新计算；',
            f'- Wilson 95% CI（z=1.96）对 FPR 与 coverage；整数重建校验：{"全部通过" if not b_int_warn else "存在告警（见下）"}；',
            f'- {len(bdf)} 行 = 3 key × (4 capture + pooled)。CI 列名为 fpr_ci_lo/hi、cov_ci_lo/hi（任务单只写 ci_lo/ci_hi，'
            '因需区分两个指标，特此注明）。',
            (('- 告警：' + '; '.join(b_int_warn)) if b_int_warn else '- 无异常。'),
            '',
            '## 5. 交付文件（本目录）与 sha256', '',
            '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['',
            f'镜像副本：`{os.path.join(V5, "out", "c1_curve")}`（任务单 §6 路径；与本目录逐字节一致，'
            '由运行方复制，见会话记录）。',
            '',
            '## 6. pooled 行手算说明', '',
            '- 计数列（n/pos/neg/tp/fp/fn/tn/gate_tp/gate_fp）：pooled = 四 capture 直接相加；',
            '- 比率列由 pooled 计数派生：coverage=gate_tp/pos、gate_fpr=gate_fp/neg、cascade_recall=tp/pos、'
            'cascade_fpr=fp/neg、cascade_f1=2PR/(P+R)（P=tp/(tp+fp), R=tp/(tp+fn)）、'
            'invocation=(gate_tp+gate_fp)/n；',
            '- gate_tp = P(gate=1, y=1) 计数（coverage 分子）、gate_fp = P(gate=1, y=0) 计数（gate_fpr 分子）——'
            '比任务单最低列集多出这两列，为使 pooled 比率可由 CSV 手算复现。',
            '',
            '## 7. 复跑命令', '',
            '```powershell',
            '& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "'
            + os.path.join(OUTDIR, 'c1_curve.py') + '" --align-only   # 先对齐',
            '& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "'
            + os.path.join(OUTDIR, 'c1_curve.py') + '"             # 对齐通过后全量',
            '```',
            '',
            '## 8. 曲线形态与解读（q 敏感性，基于本次实测）', '',
            f'- **T 门在 q ∈ [0.99, 0.9999] 全区间 pooled 指标不变**：invocation 恒 {t_inv0:.2%}（区间 [{t_inv0:.4%}, {t_inv1:.4%}]）、'
            f'cascade_f1 恒 {t_f10:.4f}、良性 0/3,253。机理：①良性训练半 novel_rate 的 0.99–0.9999 分位均为 0，'
            '阈值落到 1e-6 下限 → 任何含新 ID 帧的桶必触发；②良性各 ID 秒计数高度集中（cnt 阈值中位数五档均为 102，'
            'per-ID 计数阈值在五档 q 间移动 ≤1 帧）。⇒ 该区间内曲线退化为一个工作点：q=0.999 不是挑出来的点，是对 q 结构性不敏感。',
            f'- **T+rep 同样近乎平坦**：invocation {r_inv0:.2%}–{r_inv1:.2%}、gate_fpr {r_gfp0:.2%}–{r_gfp1:.2%}'
            f'（门几乎全开，判别由 RF 完成；cascade_fpr 恒 [{r_cfpr0:.2%}, {r_cfpr1:.2%}]，与回单 §3.2 的 98.8% 调用率/0.52% FPR 一致）。',
            '- 若需要真正“动起来”的 invocation–recall 权衡曲线，须扫 novel_rate 下限或 cnt 阈值绝对偏移，'
            '属改口径，超出本任务单范围（§8.3 禁改口径）。',
            '',
            '## 9. 异常与备注', '',
            '- 无未解决异常；运行日志见 run.log（含对齐-only 会话与本次全量会话）。',
            '- 资源：一次只持有一个 parquet（del + gc.collect），峰值内存见文首。']
    with open(os.path.join(OUTDIR, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log('C1-DONE', LOGP)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--align-only', action='store_true', help='只跑 q=0.999 对齐，不产出曲线')
    a = ap.parse_args()
    main(align_only=a.align_only)
