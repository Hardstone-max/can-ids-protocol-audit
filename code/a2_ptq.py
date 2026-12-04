# -*- coding: utf-8 -*-
"""A2：INT8 模拟量化的层对齐修正（E2）

修的问题
- legacy 把"池化后 g 的 scale"用于"池化前 h3"（cnn_v4.py:122–148 的 in3）
- 本轮在每个**实际量化点**标定：x / h1 / h2 / h3(池化前) / g(线性输入)
- 两种校准：A=验证段前 4000 窗（与 legacy 可比）；B=训练良性段均匀取样（与 val/test 都不重叠）

其它
- 重建 val/test 窗口并复算 float 分数，与 cnn_v4_scores.npy 比对（验证重建正确）
- 阈值：冻结 float 阈值 / 按 int8 验证分数重选
- 报告 ΔF1、一致率、McNemar 精确检验

内存策略：窗口落 memmap（约 1.7 GB 磁盘），RAM 只保留单个 segment。
"""
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import WORKSPACE, CH, F8, outpath, read_can, metrics, jdump, log

sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids

LOGP = outpath('out', 'a2', 'a2_run.log')
L = 64
STATE = r'E:\SCI\deployment\cmsis\cnn_v4_state.pt'
MAXW = 80000


class TinyCNN(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, 16, 5, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 5, groups=16, padding=2), nn.ReLU(),
            nn.Conv1d(16, 16, 1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(16, 2))

    def forward(self, x):
        return self.net(x)


def frame_features(df, ids, nom, pmt):
    n = len(ids)
    d = df.sort_values('ts').reset_index(drop=True)
    N = len(d)
    X = np.zeros((N, n * 3 + 2), dtype=np.float32)
    jd = d['id'].map({i: k for k, i in enumerate(ids)}).values
    known = ~np.isnan(jd)
    ki = np.where(known)[0]; kj = jd[ki].astype(np.int64)
    X[ki, kj * 3] = 1.0
    dts = d.groupby('id')['ts'].diff().values
    dv = dts[ki]
    nomj = np.array([nom.get(i_, np.inf) for i_ in d.id.values[ki]], dtype=np.float32)
    valid = np.isfinite(nomj) & (dv > 0)
    X[ki[valid], kj[valid] * 3 + 1] = np.clip(dv[valid] / nomj[valid], 0, 20)
    pmv = pmt.reindex(d.id.values).fillna(0).values
    X[ki, kj * 3 + 2] = np.abs(d[F8].values.astype(np.float32)[ki] - pmv[ki]).mean(axis=1)
    X[~known, n * 3] = 1.0
    X[:, n * 3 + 1] = pd.Series(np.where(known, 0.0, 1.0)).ewm(alpha=0.1).mean().values
    return X, d.label.values.astype(np.int64)


def pd_ewm(v, alpha=0.1):
    out = np.empty(len(v), np.float32)
    acc = 0.0
    for i, x in enumerate(v):
        acc = alpha * x + (1 - alpha) * acc
        out[i] = acc
    return out


def window_idx(n, stride, cap, rng):
    idxs = np.arange(L - 1, n, stride)
    if len(idxs) > cap:
        idxs = rng.choice(idxs, cap, replace=False); idxs.sort()
    return idxs


def fill_windows(df, ids, nom, pmt, stride, cap, rng, buf, off):
    X, y = frame_features(df, ids, nom, pmt)
    idxs = window_idx(len(y), stride, cap, rng)
    sw = np.lib.stride_tricks.sliding_window_view(X, L, axis=0)
    buf[off:off + len(idxs)] = sw[idxs - L + 1]
    ymax = np.lib.stride_tricks.sliding_window_view(y, L).max(axis=1)
    lab = ymax[idxs - L + 1].astype(np.int64)
    return len(idxs), lab


@torch.no_grad()
def score_float(model, W, bs=1024):
    out = []
    for i in range(0, len(W), bs):
        out.append(torch.softmax(model(torch.tensor(np.asarray(W[i:i + bs], dtype=np.float32))), 1)[:, 1].numpy())
    return np.concatenate(out)


def calibrate(model, W, bs=512):
    acts = {}
    hs = [model.net[0].register_forward_hook(lambda m, i, o: acts.__setitem__('x', i[0].detach())),
          model.net[2].register_forward_hook(lambda m, i, o: acts.__setitem__('h1', i[0].detach())),
          model.net[4].register_forward_hook(lambda m, i, o: acts.__setitem__('h2', i[0].detach())),
          model.net[5].register_forward_hook(lambda m, i, o: acts.__setitem__('h3', o.detach())),
          model.net[8].register_forward_hook(lambda m, i, o: acts.__setitem__('g', i[0].detach()))]
    mx = {k: 0.0 for k in ['x', 'h1', 'h2', 'h3', 'g']}
    with torch.no_grad():
        for i in range(0, len(W), bs):
            model(torch.tensor(np.asarray(W[i:i + bs], dtype=np.float32)))
            for k, a in acts.items():
                mx[k] = max(mx[k], float(a.abs().max()))
    for h in hs:
        h.remove()
    return {k: mx[k] / 127.0 + 1e-12 for k in mx}


def quant_weights(model):
    Wq = {}
    for name, p in model.named_parameters():
        if 'weight' in name:
            s = float(p.detach().abs().max()) / 127.0 + 1e-12
            Wq[name] = torch.clamp(torch.round(p.detach() / s), -127, 127) * s
    return Wq


def fq(t, s):
    return torch.clamp(torch.round(t / s), -127, 127) * s


@torch.no_grad()
def score_int8(model, W, Wq, s, bs=1024):
    ps = []
    for i in range(0, len(W), bs):
        x = fq(torch.tensor(np.asarray(W[i:i + bs], dtype=np.float32)), s['x'])
        h1 = fq(F.relu(F.conv1d(x, Wq['net.0.weight'], model.net[0].bias, padding=2)), s['h1'])
        h2 = fq(F.relu(F.conv1d(h1, Wq['net.2.weight'], model.net[2].bias, groups=16, padding=2)), s['h2'])
        h3 = fq(F.relu(F.conv1d(h2, Wq['net.4.weight'], model.net[4].bias)), s['h3'])
        g = fq(F.adaptive_avg_pool1d(h3, 1).flatten(1), s['g'])
        ps.append(torch.softmax(F.linear(g, Wq['net.8.weight'], model.net[8].bias), 1)[:, 1].numpy())
    return np.concatenate(ps)


def pick_threshold(scores, y, fpr_cap=1e-3):
    vn = scores[y == 0]; vp = scores[y == 1]
    for th in np.unique(np.concatenate([vn, vp])):   # 升序：取满足 FPR 上限的最低阈值 = 最大召回
        if (vn > th).mean() <= fpr_cap:
            return float(th)
    return 0.5


def mcnemar(y, a, b):
    d1 = int(((a == y) & (b != y)).sum()); d2 = int(((a != y) & (b == y)).sum())
    n = d1 + d2
    if n == 0:
        return d1, d2, 1.0
    from math import comb
    p = 2 * sum(comb(n, i) for i in range(0, min(d1, d2) + 1)) / (2 ** n)
    return d1, d2, float(min(1.0, p))


def main():
    t0 = time.time()
    log('A2 PTQ 层对齐修正', LOGP)
    model = TinyCNN(83)
    model.load_state_dict(torch.load(STATE, map_location='cpu', weights_only=True))
    model.eval()
    log(f'  模型 {STATE} mtime={time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(STATE)))}', LOGP)

    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    q1, q2 = float(nrm.ts.quantile(0.5)), float(nrm.ts.quantile(0.75))
    nTR = nrm[nrm.ts <= q1]; nVA = nrm[(nrm.ts > q1) & (nrm.ts <= q2)]; nTE = nrm[nrm.ts > q2]
    nom, pmt = build_nominal(nTR)
    ids = benign_ids(nom); C = len(ids) * 3 + 2
    assert C == 83
    log(f'  IDs={len(ids)} nTR={len(nTR):,} nVA={len(nVA):,} nTE={len(nTE):,}', LOGP)

    rng = np.random.default_rng(0)
    # ---- cal_B：训练良性段均匀取样 ----
    Xtr, _ = frame_features(nTR, ids, nom, pmt)
    idxs_tr = np.arange(L - 1, len(Xtr), 6)
    if len(idxs_tr) > 20000:
        rng.choice(idxs_tr, 20000, replace=False)   # 与 cnn_v4 同序消耗 rng
    step = max(1, len(idxs_tr) // 8000)
    cb = idxs_tr[::step][:4000]
    sw = np.lib.stride_tricks.sliding_window_view(Xtr, L, axis=0)
    WcalB = sw[cb - L + 1].astype(np.float16)
    del Xtr, sw
    log(f'  cal_B 窗={len(WcalB)}', LOGP)

    # ---- 窗口落 memmap ----
    Wva = np.memmap(outpath('out', 'a2', 'Wva.dat'), dtype=np.float16, mode='w+', shape=(MAXW, C, L))
    Wte = np.memmap(outpath('out', 'a2', 'Wte.dat'), dtype=np.float16, mode='w+', shape=(MAXW, C, L))
    yva = np.zeros(MAXW, np.int64); yte = np.zeros(MAXW, np.int64)
    nva = nte = 0

    def add(split, df, stride, cap):
        nonlocal nva, nte
        if split == 'tr':
            # 只消耗 rng，不建窗口（长度与排序无关）
            window_idx(len(df), stride, cap, rng)
            return
        buf = Wva if split == 'va' else Wte
        off = nva if split == 'va' else nte
        k, lab = fill_windows(df, ids, nom, pmt, stride, cap, rng, buf, off)
        if split == 'va':
            yva[off:off + k] = lab; nva += k
        else:
            yte[off:off + k] = lab; nte += k

    add('va', nVA, 6, 20000)
    add('te', nTE, 6, 20000)
    log(f'  正常段: va={nva} te={nte} ({time.time()-t0:.0f}s)', LOGP)
    for fn in ['dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']:
        d = read_can(os.path.join(CH, fn + '.parquet')); d['ts'] -= d['ts'].min()
        a = d[d.label == 1]
        qa, qb = float(a.ts.quantile(0.4)), float(a.ts.quantile(0.5))
        add('tr', d[d.ts <= qa], 6, 12000)
        add('va', d[(d.ts > qa) & (d.ts <= qb)], 5, 15000)
        add('te', d[d.ts > qb], 5, 15000)
        del d, a
        log(f'  {fn}: va={nva} te={nte} ({time.time()-t0:.0f}s)', LOGP)

    Wva.flush(); Wte.flush()
    yva = yva[:nva]; yte = yte[:nte]
    log(f'  窗口总数 va={nva} te={nte} pos_te={int(yte.sum())}', LOGP)

    # ---- 校准 ----
    sA = calibrate(model, Wva[:4000])
    sB = calibrate(model, WcalB)
    Wq = quant_weights(model)
    log('  scale A: ' + ', '.join(f'{k}={v:.6g}' for k, v in sA.items()), LOGP)
    log('  scale B: ' + ', '.join(f'{k}={v:.6g}' for k, v in sB.items()), LOGP)

    # ---- 分数 ----
    sf_va = score_float(model, Wva); sf_te = score_float(model, Wte)
    si_va, si_te = score_int8(model, Wva, Wq, sA), score_int8(model, Wte, Wq, sA)
    sj_va, sj_te = score_int8(model, Wva, Wq, sB), score_int8(model, Wte, Wq, sB)
    log(f'  打分完成 ({time.time()-t0:.0f}s)', LOGP)

    # ---- 存档比对 ----
    out = {'calibration': {'A_val_first4000': sA, 'B_train_uniform4000': sB},
           'n': dict(va=nva, te=nte, pos=int(yte.sum())), 'results': {}}
    arch = np.load(os.path.join(WORKSPACE, 'cnn_v4_scores.npy'))
    ay = np.load(os.path.join(WORKSPACE, 'cnn_v4_labels.npy'))
    if len(arch) == nte:
        out['archived_check'] = dict(n=int(len(arch)),
                                     max_abs_diff=float(np.abs(arch - sf_te).max()),
                                     corr=float(np.corrcoef(arch, sf_te)[0, 1]),
                                     label_equal=bool((ay == yte).all()),
                                     pred_agree=float(((arch > 0.5) == (sf_te > 0.5)).mean()))
        log(f'  archive: max|Δ|={out["archived_check"]["max_abs_diff"]:.3e} '
            f'corr={out["archived_check"]["corr"]:.6f} labels={out["archived_check"]["label_equal"]}', LOGP)
    else:
        out['archived_check'] = dict(error=f'size mismatch {len(arch)} vs {nte}')
        log('  archive 长度不一致，未比对', LOGP)

    h_f = pick_threshold(sf_va, yva)
    h_A = pick_threshold(si_va, yva)
    h_B = pick_threshold(sj_va, yva)
    log(f'  阈值 float={h_f:.6f} int8A={h_A:.6f} int8B={h_B:.6f}', LOGP)

    def ev(scores, th):
        return metrics(yte, (scores > th).astype(int))

    res = {'float': ev(sf_te, h_f),
           'int8A_frozen': ev(si_te, h_f),
           'int8A_recal': ev(si_te, h_A),
           'int8B_recal': ev(sj_te, h_B)}
    yf = (sf_te > h_f).astype(int)
    for k, s, th in [('int8A_frozen', si_te, h_f), ('int8A_recal', si_te, h_A), ('int8B_recal', sj_te, h_B)]:
        yq = (s > th).astype(int)
        d1, d2, p = mcnemar(yte, yf, yq)
        res[k].update(dict(agree=float((yf == yq).mean()), mcnemar_d1=d1, mcnemar_d2=d2, mcnemar_p=p))
        log(f'  [{k}] F1={res[k]["F1"]:.4f} FPR={res[k]["FPR"]} FP={res[k]["fp"]} FN={res[k]["fn"]} '
            f'agree={res[k]["agree"]:.5f} p={p:.3g}', LOGP)

    out['results'] = res
    out['thresholds'] = dict(float=h_f, int8A=h_A, int8B=h_B)
    out['elapsed_s'] = round(time.time() - t0, 1)
    jdump(out, outpath('out', 'a2', 'a2_ptq.json'))
    np.save(outpath('out', 'a2', 'labels.npy'), yte)
    np.save(outpath('out', 'a2', 'sf_te.npy'), sf_te)
    np.save(outpath('out', 'a2', 'si_te_A.npy'), si_te)
    np.save(outpath('out', 'a2', 'sj_te_B.npy'), sj_te)
    for p in [outpath('out', 'a2', 'Wva.dat'), outpath('out', 'a2', 'Wte.dat')]:
        try:
            os.remove(p)
        except OSError:
            pass
    log('A2-DONE', LOGP)


if __name__ == '__main__':
    main()
