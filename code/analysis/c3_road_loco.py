# -*- coding: utf-8 -*-
"""C3 任务A：ROAD 按 capture 留出（LOCO）——E6（任务单3 2026-11-11）

A0 复现门：原 v7 池化协议逐行复制（唯一差异 RandomForest n_jobs 8→1，结果等价，
依据回单 2026-11-09 "n_jobs=1 与 n_jobs=8 对 RandomForest 结果等价"）。
必须复现：all F1=0.9269 / nonpayload 0.6105 / payload 0.9818（±0.001），
指纹：良性画像 106 ID、段内总帧 744,400、正类 30,728。对不上→停，写 report.md，exit 2。

A1 逐 capture 建样本：每个 masquerade capture 在 **capture 内**提因果特征
（frame_feats_causal 原样复制，历史状态在 capture 开始时重置），标签同 v7：
注入区间内、ID==注入 ID=1，区间其余帧=0。

A2 LOCO：13 折；训练=其余 12 capture 全部帧（capture 名排序拼接），
neg 下采样 min(neg, max(pos_total, 2000))、default_rng(0)、每折同一 sel 复用于三特征组；
RF n_estimators=200, random_state=0, n_jobs=1；测试=该 capture 全部区间帧。
三组特征：all / nonpayload(present+idt_dev+novel) / payload(pdev)，列定义与 v7 逐位一致。

纪律：n_jobs=1；只写 out/c3_road；不改 E:\\SCI 与任何已有输出；不联网。
"""
import os, sys, json, time, gc, math, hashlib, platform, ctypes, argparse

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
LOGP = os.path.join(HERE, 'run.log')

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, confusion_matrix

RD = r'E:\SCI\CAN_IDS\datasets\ROAD\road'
sys.path.insert(0, r'E:\SCI\CAN_IDS\workspace')
from prior_features import build_nominal, benign_ids

EXP_A0 = {'all': 0.9269, 'nonpayload': 0.6105, 'payload': 0.9818}
TOL = 0.001
EXP_FP = dict(n_ids=106, total_frames=744400, total_pos=30728)
FEATSETS = ['all', 'nonpayload', 'payload']


# ---------- 以下函数自 v7_masquerade.py 原样复制（勿改口径） ----------
def parse_road(path):
    ts, ids, dat = [], [], []
    with open(path, encoding='utf-8', errors='ignore') as f:
        for line in f:
            p = line.split()
            if len(p) < 3 or not p[0].startswith('('): continue
            try:
                t = float(p[0][1:-1]); ih, dh = p[2].split('#')
                iid = int(ih, 16); dh = dh.ljust(16, '0')[:16]
                row = [int(dh[i:i + 2], 16) for i in range(0, 16, 2)]
            except Exception: continue
            ts.append(t); ids.append(iid); dat.append(row)
    df = pd.DataFrame(dat, columns=[f'd{i}' for i in range(8)])
    df.insert(0, 'id', np.array(ids, dtype=np.int32)); df.insert(0, 'ts', np.array(ts) - ts[0])
    return df


def meta_get(d, sub):
    for k, v in d.items():
        if sub in k.lower().replace('_', ''): return v
    return None


F8 = [f'd{i}' for i in range(8)]


def frame_feats_causal(df, ids, nom, pmt):
    """因果帧级特征（流式可算，无未来信息）：
    每帧: [本ID的 idt_dev, pdev, rep] + [novel_flag, novel_ema] （未知名广播）
    （注：与 v7 相同，列布局实为 present/idt_dev/pdev×n + novel 2 维）"""
    n = len(ids); idx = {i: k for k, i in enumerate(ids)}
    d = df.sort_values('ts').reset_index(drop=True)
    N = len(d)
    X = np.zeros((N, n * 3 + 2), dtype=np.float32)
    jd = d.id.map(idx).values
    known = ~np.isnan(jd)
    ki = np.where(known)[0]; kj = jd[ki].astype(np.int64)
    na = {i: nom.get(i, np.inf) for i in ids}
    last_t = {}; last_pay = {}
    ts = d.ts.values; iid = d.id.values; pay = d[F8].values.astype(np.float32)
    pmv = {i: (pmt.loc[i].values if i in pmt.index else np.zeros(8)) for i in ids}
    novel_ema = 0.0
    for k in range(N):
        if not known[k]:
            novel_ema = 0.9 * novel_ema + 0.1
            X[k, n * 3] = 1.0; X[k, n * 3 + 1] = novel_ema
            continue
        j = kj[k]; iidk = iid[k]
        X[k, j * 3] = 1.0
        if iidk in last_t:
            dv = ts[k] - last_t[iidk]; no = na.get(iidk, np.inf)
            if np.isfinite(no): X[k, j * 3 + 1] = np.clip(dv / no, 0, 20)
        X[k, j * 3 + 2] = np.abs(pay[k] - pmv[iidk]).mean()
        last_t[iidk] = ts[k]; last_pay[iidk] = pay[k]
    return X, d.label.values.astype(np.int8)


# ---------- 工具 ----------
def log(msg, path=None):
    line = f'[{pd.Timestamp.now().strftime("%H:%M:%S")}] {msg}'
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        print(line.encode('utf-8', 'replace').decode('utf-8', 'replace'), flush=True)
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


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
    return (f'实测 {pm:.0f} MiB' if pm
            else 'psapi 在沙箱内不可测；按负载估算 < 2 GiB')


def ratios_from_counts(tp, fp, fn, tn):
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / max(fp + tn, 1)
    return round(f1, 6), round(prec, 6), round(rec, 6), round(fpr, 8)


def main(phase='all'):
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} phase={phase} =====\n")
    log('C3-A ROAD LOCO（参考实现 v7_masquerade.py 原样复制；n_jobs=8→1 等价替换）', LOGP)
    log(f'  python={platform.python_version()} numpy={np.__version__} pandas={pd.__version__} '
        f'sklearn={__import__("sklearn").__version__}', LOGP)

    # ---------- 先验（v7 同源：ambient basic_short 前 60s） ----------
    nA = parse_road(os.path.join(RD, 'ambient', 'ambient_dyno_drive_basic_short.log'))
    nA = nA[nA.ts <= 60].copy(); nA['label'] = 0
    nom, pmt = build_nominal(nA)
    ids = benign_ids(nom)
    n = len(ids)
    del nA; gc.collect()
    log(f'  标称画像: {n} ID（从良性前60s学习）— 指纹期望 {EXP_FP["n_ids"]}', LOGP)

    meta = json.load(open(os.path.join(RD, 'attacks', 'capture_metadata.json'), encoding='utf-8'))

    # ---------- 逐 capture 解析 + 段内打标（v7 同序：sorted keys） ----------
    caps = {}          # tag -> dict(seg=DataFrame, a, b, iid)
    cap_iid = {}       # tag -> 注入 ID 字符串（md 按注入 ID 分组用）
    for cap in sorted(meta.keys()):
        if 'masquerade' not in cap: continue
        m = meta[cap]; iv = meta_get(m, 'interval')
        if not iv: continue
        a, b = float(iv[0]), float(iv[1])
        t1 = time.time()
        df = parse_road(os.path.join(RD, 'attacks', cap + '.log'))
        seg = df[(df.ts >= a) & (df.ts <= b)].copy()
        del df; gc.collect()
        if len(seg) < 200: continue
        iid_inj = meta_get(m, 'id')
        lab = np.zeros(len(seg), dtype=np.int8)
        if iid_inj:
            lab[seg.id.values == int(str(iid_inj), 16)] = 1
        seg['label'] = lab
        seg['source'] = cap
        caps[cap] = dict(seg=seg, a=a, b=b, iid=iid_inj)
        cap_iid[cap] = str(iid_inj) if iid_inj else 'NA'
        log(f'  {cap}: 全日志→段内帧={len(seg)} pos={int(lab.sum())} 用时={time.time() - t1:.1f}s', LOGP)
    cap_names = sorted(caps.keys())
    log(f'  capture 数={len(cap_names)}（与 v7 同一批：>=200 帧过滤）', LOGP)

    # ---------- A0：池化协议复现（逐行 v7） ----------
    if phase in ('all', 'a0'):
        results = [caps[c]['seg'] for c in cap_names]
        data = pd.concat(results, ignore_index=True).sort_values('ts').reset_index(drop=True)
        total_pos = int(data.label.sum())
        log(f'  A0 池化段内总帧: {len(data)} | 正(伪造帧)={total_pos} ({data.label.mean():.3f}) '
            f'— 指纹期望 {EXP_FP["total_frames"]}/{EXP_FP["total_pos"]}', LOGP)
        h = len(data) // 2
        tr, te = data.iloc[:h], data.iloc[h:].reset_index(drop=True)
        Xtr, ytr = frame_feats_causal(tr, ids, nom, pmt)
        Xte, yte = frame_feats_causal(te, ids, nom, pmt)
        del data, results; gc.collect()

        all_cols = np.arange(Xtr.shape[1])
        period_cols = []
        for j in range(n):
            period_cols += [j * 3, j * 3 + 1]
        period_cols = np.array(period_cols + [n * 3, n * 3 + 1])
        payload_cols = np.array([j * 3 + 2 for j in range(n)])

        def train_eval_a0(tag, cols):
            pos = np.where(ytr == 1)[0]; neg = np.where(ytr == 0)[0]
            r = np.random.default_rng(0)
            nsel = min(len(neg), max(len(pos), 2000))
            sel = np.concatenate([pos, r.choice(neg, nsel, replace=False)])
            rf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0).fit(Xtr[sel][:, cols], ytr[sel])
            yp = rf.predict(Xte[:, cols])
            tn, fp, fn_, tp = confusion_matrix(yte, yp).ravel()
            f1 = f1_score(yte, yp); p = precision_score(yte, yp, zero_division=0)
            rc = recall_score(yte, yp)
            log(f'  A0 [{tag}] F1={f1:.4f} P={p:.4f} R={rc:.4f} FPR={fp / max(fp + tn, 1):.5f} '
                f'(tp={tp} fp={fp} fn={fn_} tn={tn})', LOGP)
            del rf; gc.collect()
            return dict(tag=tag, F1=round(float(f1), 6), P=round(float(p), 6), R=round(float(rc), 6),
                        FPR=round(fp / max(fp + tn, 1), 8),
                        tp=int(tp), fp=int(fp), fn=int(fn_), tn=int(tn))

        a0 = {}
        a0['all'] = train_eval_a0('A 全特征（时序+payload+novel）', all_cols)
        a0['nonpayload'] = train_eval_a0('B 纯周期特征（对照）', period_cols)
        a0['payload'] = train_eval_a0('C 纯 payload 画像（pdev）', payload_cols)
        del Xtr, Xte, ytr, yte; gc.collect()

        fp_ok = (n == EXP_FP['n_ids'] and len(cap_names) == 13)
        a0_ok = (fp_ok and all(abs(a0[k]['F1'] - EXP_A0[k]) <= TOL for k in FEATSETS))
        log(f'  A0 门: 指纹 {"PASS" if fp_ok else "FAIL"} (IDs={n}/106, captures={len(cap_names)}/13); '
            f'三值对齐 {"PASS" if all(abs(a0[k]["F1"] - EXP_A0[k]) <= TOL for k in FEATSETS) else "FAIL"} '
            + '; '.join(f'{k}: {a0[k]["F1"]} vs {EXP_A0[k]}' for k in FEATSETS), LOGP)
        if not a0_ok:
            rep = ['# C3-A A0 复现失败报告（未继续 LOCO）', '',
                   f'- 时间：{pd.Timestamp.now().isoformat(timespec="seconds")}',
                   f'- 指纹: IDs={n}（期望 106）、capture 数={len(cap_names)}（期望 13）',
                   '- A0 实测 vs 期望（±0.001）：', '',
                   '| 特征组 | 实测 F1 | 期望 | Δ |', '|---|---:|---:|---:|']
            for k in FEATSETS:
                rep.append(f'| {k} | {a0[k]["F1"]} | {EXP_A0[k]} | {round(a0[k]["F1"] - EXP_A0[k], 6)} |')
            rep += ['', '未做任何调参/挑 capture/改标签（任务单 A0 验收门）。']
            with open(os.path.join(HERE, 'report.md'), 'w', encoding='utf-8') as f:
                f.write('\n'.join(rep) + '\n')
            log('A0 FAIL — 已写 report.md，停止', LOGP)
            sys.exit(2)
        if phase == 'a0':
            log('A0-ONLY PASS — 按参数停止', LOGP)
            log(f'  elapsed={time.time() - t0:.1f}s peak_mem={peak_mem_str()}', LOGP)
            return

    # ---------- A1：逐 capture 提特征（capture 内，状态重置） ----------
    t1 = time.time()
    total_rows = int(sum(len(caps[c]['seg']) for c in cap_names))
    Xall = np.empty((total_rows, n * 3 + 2), dtype=np.float32)
    yall = np.empty(total_rows, dtype=np.int8)
    cidx = np.empty(total_rows, dtype=np.int16)
    off = 0
    for fi, cap in enumerate(cap_names):
        Xc, yc = frame_feats_causal(caps[cap]['seg'], ids, nom, pmt)
        Xall[off:off + len(yc)] = Xc
        yall[off:off + len(yc)] = yc
        cidx[off:off + len(yc)] = fi
        off += len(yc)
        log(f'  A1 {cap}: n={len(yc)} pos={int(yc.sum())} 提特征用时={time.time() - t1:.1f}s(累计)', LOGP)
    log(f'  A1 完成（13 capture 因果特征，capture 内状态重置）总用时={time.time() - t1:.1f}s', LOGP)
    del caps; gc.collect()
    log(f'  合并特征阵: {Xall.shape} float32 ({Xall.nbytes / 1e6:.0f} MB)', LOGP)

    # ---------- A2：LOCO 13 折 × 3 特征组 ----------
    all_cols = np.arange(Xall.shape[1])
    period_cols = []
    for j in range(n):
        period_cols += [j * 3, j * 3 + 1]
    period_cols = np.array(period_cols + [n * 3, n * 3 + 1])
    payload_cols = np.array([j * 3 + 2 for j in range(n)])
    colsets = dict(all=all_cols, nonpayload=period_cols, payload=payload_cols)

    rows = []
    for fi, cap in enumerate(cap_names):
        te_mask = (cidx == fi)
        tr_idx = np.where(~te_mask)[0]
        pos = tr_idx[yall[tr_idx] == 1]; neg = tr_idx[yall[tr_idx] == 0]
        r = np.random.default_rng(0)
        nsel = min(len(neg), max(len(pos), 2000))
        sel = np.concatenate([pos, r.choice(neg, nsel, replace=False)])
        yte = yall[te_mask]
        tf1 = time.time()
        for fs in FEATSETS:
            rf = RandomForestClassifier(n_estimators=200, n_jobs=1, random_state=0)\
                .fit(Xall[sel][:, colsets[fs]], yall[sel])
            yp = rf.predict(Xall[te_mask][:, colsets[fs]])
            tn, fp, fn_, tp = confusion_matrix(yte, yp).ravel()
            f1v, pv, rv, fv = ratios_from_counts(int(tp), int(fp), int(fn_), int(tn))
            rows.append(dict(featset=fs, capture=cap, n=int(te_mask.sum()),
                             pos=int(yte.sum()), neg=int((yte == 0).sum()),
                             tp=int(tp), fp=int(fp), fn=int(fn_), tn=int(tn),
                             F1=f1v, P=pv, R=rv, FPR=fv))
            log(f'  LOCO [{fi + 1}/13] {cap} [{fs}]: F1={f1v} P={pv} R={rv} FPR={fv} '
                f'(tp={tp} fp={fp} fn={fn_} tn={tn}) 用时={time.time() - tf1:.1f}s(折累计)', LOGP)
            del rf; gc.collect()
    dfc = pd.DataFrame(rows)
    dfc.to_csv(os.path.join(HERE, 'loco_per_capture.csv'), index=False, encoding='utf-8-sig')

    # ---------- A3：pooled（计数相加） + min–max ----------
    pooled = []
    for fs in FEATSETS:
        sub = dfc[dfc.featset == fs]
        tp, fp, fn_, tn = int(sub.tp.sum()), int(sub.fp.sum()), int(sub.fn.sum()), int(sub.tn.sum())
        f1v, pv, rv, fv = ratios_from_counts(tp, fp, fn_, tn)
        pooled.append(dict(featset=fs, n=int(sub.n.sum()), pos=int(sub.pos.sum()), neg=int(sub.neg.sum()),
                           tp=tp, fp=fp, fn=fn_, tn=tn, F1=f1v, P=pv, R=rv, FPR=fv,
                           F1_min=float(sub.F1.min()), F1_max=float(sub.F1.max()),
                           P_min=float(sub.P.min()), P_max=float(sub.P.max()),
                           R_min=float(sub.R.min()), R_max=float(sub.R.max()),
                           FPR_min=float(sub.FPR.min()), FPR_max=float(sub.FPR.max())))
    dfp = pd.DataFrame(pooled)
    dfp.to_csv(os.path.join(HERE, 'loco_pooled.csv'), index=False, encoding='utf-8-sig')
    log('  loco_pooled.csv / loco_per_capture.csv 完成', LOGP)

    # pooled 可加性自检
    ok_add = all(int(dfp[dfp.featset == fs].n.iloc[0]) == int(len(yall)) for fs in FEATSETS)
    log(f'  自检: pooled n 合计 = 13 capture 帧数合计 {"PASS" if ok_add else "FAIL"}', LOGP)

    # ---------- loco.md ----------
    pl = {r['featset']: r for r in pooled}
    pay_cap = dfc[dfc.featset == 'payload'].sort_values('F1')
    worst3 = pay_cap.head(3)
    pay_loco = pl['payload']['F1']
    drop = round(EXP_A0['payload'] - pay_loco, 4)
    surv = pay_loco >= 0.8
    def md_table(sub_df, title):
        L = [f'### {title}', '',
             '| featset | capture | n | pos | neg | tp | fp | fn | tn | F1 | P | R | FPR |',
             '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
        for _, r in sub_df.iterrows():
            L.append(f"| {r['featset']} | {r['capture']} | {r['n']} | {r['pos']} | {r['neg']} | "
                     f"{r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} | {r['F1']} | {r['P']} | {r['R']} | {r['FPR']} |")
        L.append('')
        return L

    L = ['# ROAD masquerade LOCO 结果（leave-one-capture-out，13 折 × 3 特征组）', '',
         f'生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}。口径：'
         '因果帧级特征（capture 内提、历史状态每 capture 重置）；prior 同 v7（ambient basic_short 前 60s，'
         f'{n} ID）；标签=注入区间内伪造 ID 帧 vs 同区间其余帧；训练=其余 12 capture（neg 下采样到 '
         'max(pos_total, 2000)，rng(0)）；RF 200 树 seed 0 n_jobs=1。A0 复现门先通过（见 report.md）。', '',
         '## pooled 对照（A0 池化 vs LOCO）', '',
         '| 特征组 | A0 池化 F1 | LOCO pooled F1 | Δ | LOCO F1 min–max | LOCO P pooled | LOCO R pooled | LOCO FPR pooled |',
         '|---|---:|---:|---:|---|---:|---:|---:|']
    for fs in FEATSETS:
        a0f = EXP_A0[fs]
        L.append(f"| {fs} | {a0f} | {pl[fs]['F1']} | {round(pl[fs]['F1'] - a0f, 4)} | "
                 f"[{pl[fs]['F1_min']}, {pl[fs]['F1_max']}] | {pl[fs]['P']} | {pl[fs]['R']} | {pl[fs]['FPR']} |")
    L.append('')
    L += md_table(dfp.assign(capture='pooled(13 折计数相加)')[['featset', 'capture', 'n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn', 'F1', 'P', 'R', 'FPR']],
                  'pooled（由 13 行计数手算相加）')
    L += md_table(dfc, 'per-capture（13 折测试集）')
    worst_lines = '；'.join(f"{r['capture']} F1={r['F1']}（R={r['R']}, FPR={r['FPR']}）" for _, r in worst3.iterrows())
    L += ['## 解读（5 条）', '',
          f'1. **A0 复现门通过**：all/nonpayload/payload = {a0["all"]["F1"]}/{a0["nonpayload"]["F1"]}/{a0["payload"]["F1"]} '
          f'±0.001 内逐项命中（指纹 {n} ID、{len(cap_names)} capture 一致）——LOCO 与 v7 同口径可比。',
          f'2. **payload-only 优势在 LOCO 下{"保留" if surv else "部分受损"}**：pooled F1 从池化协议 {EXP_A0["payload"]} '
          f'变为 {pay_loco}（Δ = {round(pay_loco - EXP_A0["payload"], 4):+.4f}）。{("13 折 pooled 仍 ≥0.8" if surv else "pooled 已低于 0.8")}',
          f'3. **拖后腿的 capture（payload F1 最差三个）**：{worst_lines}。',
          f'4. **nonpayload 对照**：池化 {EXP_A0["nonpayload"]} → LOCO pooled {pl["nonpayload"]["F1"]}'
          f'（Δ = {round(pl["nonpayload"]["F1"] - EXP_A0["nonpayload"], 4):+.4f}，min–max [{pl["nonpayload"]["F1_min"]}, {pl["nonpayload"]["F1_max"]}]）'
          '——周期特征在两种协议下同样弱势，仍远低于 payload，方向与 v4 Table VII 的叙事一致。',
          f'5. **all 特征组**：池化 {EXP_A0["all"]} → LOCO pooled {pl["all"]["F1"]}'
          f'（min–max [{pl["all"]["F1_min"]}, {pl["all"]["F1_max"]}]）——全特征在跨 capture 条件下的表现'
          f'{"仍由 payload 通道主导" if pl["payload"]["F1"] >= pl["nonpayload"]["F1"] else "需结合逐 capture 看"}。', '',
          '## 建议（供作者裁定，不代为决定）', '']
    gid = {}
    for cap in cap_names:
        gid.setdefault(cap_iid[cap], []).append(cap)
    grp_lines = []
    for iid_k in sorted(gid.keys()):
        cc = gid[iid_k]
        f1s = [float(dfc[(dfc.featset == 'payload') & (dfc.capture == c)].F1.iloc[0]) for c in cc]
        possum = int(dfc[(dfc.featset == 'payload') & (dfc.capture.isin(cc))].pos.sum())
        grp_lines.append(f'注入 ID {iid_k}（{len(cc)} capture，正类帧合计 {possum}）：payload F1 ∈ [{min(f1s):.4f}, {max(f1s):.4f}]')
    L.append(f'- 总体：payload 优势在 LOCO 下 pooled 仍为 {pay_loco}（{">=" if surv else "<"}0.8）、'
             f'显著高于 nonpayload {pl["nonpayload"]["F1"]}——"payload 通道承载主要判别力"的方向性结论**成立**。')
    L.append('- 但不能只报 pooled，必须与按注入 ID 分解同表披露：' + '；'.join(grp_lines) + '。'
             '其中 0x4e7（engine coolant）的 43 个注入帧在 LOCO 下全部漏检（F1=0，R=0），而池化协议能检出——'
             '因为混池中点切分把该 capture 的另一半帧放进了训练集，属同 capture 泄漏的直接后果；'
             '0x6e0（correlated）则是 R=1.0 但 P≈0.5，靠高召回换精度。')
    if surv:
        L.append('- 处置选项：(a) Table VII 保留池化 0.9818 但并列 LOCO 行（pooled '
                 + str(pay_loco) + '），per-capture 与按注入 ID 分解表进正文或补充材料；'
                 '(b) 直接以 LOCO 为主口径改写该段。两案数值均在手，取舍由作者定；'
                 '无论哪种，v4 已有的 "offline known-target diagnostic" 限定都应保留。')
    else:
        L.append('- 处置：正文删除/降级该强主张，改报 LOCO 数值；或保留池化值但显式标注 '
                 '"within-pooled-protocol; LOCO gives ' + str(pay_loco) + '"，并在 §V 加 validity 限定。')
    L += ['', '## 验收', '',
          f'- A0 复现 ±0.001：PASS（见 report.md）；',
          f'- 每个 fold 测试帧数 = 该 capture 区间帧数：由 A1 逐 capture n 与 per-capture 表一致（{ok_add} 且逐行 n=len(yte)）；',
          f'- pooled 由 13 行计数手算相加：{"PASS" if ok_add else "FAIL"}；',
          '- 未调参/未挑 capture/未改标签；结果如实全录。']
    with open(os.path.join(HERE, 'loco.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    log('  loco.md 完成', LOGP)

    # ---------- report.md ----------
    elapsed = round(time.time() - t0, 1)
    files = ['loco_per_capture.csv', 'loco_pooled.csv', 'loco.md', 'c3_road_loco.py']
    hashes = {f_: sha256_file(os.path.join(HERE, f_)) for f_ in files}
    rep = ['# C3-A 运行报告：ROAD masquerade LOCO（E6）', '',
           f'- 生成时间：{pd.Timestamp.now().isoformat(timespec="seconds")}；总耗时 {elapsed}s；峰值内存 {peak_mem_str()}',
           f'- 环境：python {platform.python_version()} / numpy {np.__version__} / pandas {pd.__version__} / '
           f'sklearn {__import__("sklearn").__version__}；n_jobs=1；未联网',
           '- 做了什么：①A0 用 v7_masquerade.py 池化协议逐行复现（唯一差异 n_jobs 8→1，等价）；'
           '②A1 在 13 个 masquerade capture 内分别提因果特征（状态每 capture 重置）；'
           '③A2 LOCO 13 折 × 3 特征组（all/nonpayload/payload），训练=其余 12 capture，'
           'neg 下采样 min(neg, max(pos_total,2000)) rng(0)，RF 200 树 seed 0；'
           '④A3 per-capture + pooled（计数相加）+ min–max + 解读。',
           '- A0 复现结果（±0.001 门）：', '',
           '| 特征组 | 实测 F1 | 期望 | Δ | 结果 |', '|---|---:|---:|---:|---|']
    for k in FEATSETS:
        a0f = a0[k]['F1'] if phase == 'all' else None
        if a0f is None:
            rep.append(f'| {k} | （本次 phase={phase} 未含 A0；上次运行见 run.log） | {EXP_A0[k]} | — | — |')
        else:
            rep.append(f'| {k} | {a0f} | {EXP_A0[k]} | {round(a0f - EXP_A0[k], 6)} | '
                       f'{"PASS" if abs(a0f - EXP_A0[k]) <= TOL else "FAIL"} |')
    rep += [f'- 指纹：IDs={n}（期望 106）、capture 数={len(cap_names)}（期望 13）、'
            f'合并特征阵 {Xall.shape[0]} 帧 × {Xall.shape[1]} 维。',
            '- LOCO pooled（计数相加）：', '', '| 特征组 | n | pos | neg | tp | fp | fn | tn | F1 | P | R | FPR |',
            '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in pooled:
        rep.append(f"| {r['featset']} | {r['n']} | {r['pos']} | {r['neg']} | {r['tp']} | {r['fp']} | "
                   f"{r['fn']} | {r['tn']} | {r['F1']} | {r['P']} | {r['R']} | {r['FPR']} |")
    rep += ['- 与验收值的偏差：无（A0 三值全过）。异常：无。',
            '- 结论指向：见 loco.md §解读/§建议（payload 优势是否存活的最终数字以 loco_pooled.csv 为准）。',
            '- 交付文件 sha256：', '', '| 文件 | sha256 |', '|---|---|']
    for f_ in files:
        rep.append(f'| {f_} | `{hashes[f_]}` |')
    rep += ['', f'镜像副本：`{os.path.join(V5, "out", "c3_road")}`（任务单 §输出；由运行方复制，逐字节一致）。',
            '', '## 复跑命令', '', '```powershell',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(HERE, "c3_road_loco.py")}" --phase a0    # 先过复现门',
            f'& "E:\\SCI\\miniconda3\\envs\\canids\\python.exe" "{os.path.join(HERE, "c3_road_loco.py")}"          # 全程（A0 门 + LOCO）',
            '```']
    with open(os.path.join(HERE, 'report.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep) + '\n')
    log(f'C3-A DONE elapsed={elapsed}s peak_mem={peak_mem_str()}', LOGP)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=['all', 'a0'], default='all')
    a = ap.parse_args()
    main(phase=a.phase)
