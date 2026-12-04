# -*- coding: utf-8 -*-
"""验收 GML 的 c1_curve：与 a1 对齐、pooled 手算、Wilson 复算、曲线平坦性、文件哈希。"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath

G = outpath('门控曲线与per-capture区间_GML', 'out', 'c1_curve')
curve = pd.read_csv(os.path.join(G, 'curve.csv'))
a1 = json.load(open(outpath('out', 'a1', 'a1_intact.json'), encoding='utf-8'))

print('curve.csv 行数', len(curve), '列', list(curve.columns))
print('\n=== 1) q=0.999 与 a1 对齐（T, pooled） ===')
ref = {}
for tag in ['dos', 'fuzzy', 'gear', 'rpm']:
    p = a1['results']['intact_rf|T|cascade|any'][tag]
    ref[tag] = p
q999 = curve[(curve.q == 0.999) & (curve.gate == 'T')]
for _, r in q999.iterrows():
    if r.capture == 'pooled':
        continue
    p = ref[r.capture]
    ok = (r.n == p['n'] and r.pos == p['pos'] and r.neg == p['neg']
          and r.tp == p['tp'] and r.fp == p['fp'] and r.fn == p['fn'] and r.tn == p['tn'])
    print(f'  {r.capture:6s} counts {"EXACT" if ok else "DIFF"}  F1={r.cascade_f1:.4f} (a1 {p["F1"]:.4f})')

print('\n=== 2) pooled 手算复现 ===')
for q in sorted(curve.q.unique()):
    for g in ['T', 'T+rep']:
        sub = curve[(curve.q == q) & (curve.gate == g) & (curve.capture != 'pooled')]
        pool = curve[(curve.q == q) & (curve.gate == g) & (curve.capture == 'pooled')].iloc[0]
        s = sub[['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn']].sum()
        ok = all(int(s[c]) == int(pool[c]) for c in ['n', 'pos', 'neg', 'tp', 'fp', 'fn', 'tn'])
        f1 = 2 * pool.tp / (2 * pool.tp + pool.fp + pool.fn)
        print(f'  q={q:<7} {g:<5} counts {"OK" if ok else "MISMATCH"}  F1={pool.cascade_f1:.4f} recalc={f1:.4f}')

print('\n=== 3) 曲线是否平坦（T） ===')
t = curve[(curve.gate == 'T') & (curve.capture == 'pooled')].sort_values('q')
print(t[['q', 'coverage', 'gate_fpr', 'cascade_recall', 'cascade_fpr', 'cascade_f1', 'invocation']].to_string(index=False))
print('invocation 极差:', t.invocation.max() - t.invocation.min(),
      ' coverage 极差:', t.coverage.max() - t.coverage.min())

print('\n=== 4) Wilson CI 复算（per_capture.csv） ===')
pc = pd.read_csv(os.path.join(G, 'per_capture.csv'))
def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 1.0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)
bad = 0
for _, r in pc.iterrows():
    if r.fpr_ci_lo is np.nan or pd.isna(r.fpr_ci_lo):
        continue
    lo, hi = wilson(r.fp, r.neg)
    ok = abs(lo - r.fpr_ci_lo) < 5e-4 and abs(hi - r.fpr_ci_hi) < 5e-4
    if not ok:
        bad += 1
        print(f'  CI 不一致 {r.key} {r.capture}: csv=[{r.fpr_ci_lo},{r.fpr_ci_hi}] recalc=[{lo:.4f},{hi:.4f}]')
print('  CI 检查：不一致行数 =', bad, f'/ {len(pc)}')

print('\n=== 5) 既有文件是否被改动 ===')
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()
a1p = outpath('out', 'a1', 'a1_intact.json')
print('  a1_intact.json vs .prev:', 'SAME' if sha(a1p) == sha(a1p + '.prev') else 'CHANGED')
man = json.load(open(outpath('data', 'manifest_a0.json'), encoding='utf-8'))
changed = 0
for g in man['groups'].values():
    for r in g:
        if r.get('status') != 'ok':
            continue
        if sha(r['path']) != r['sha256']:
            changed += 1
            print('  CHANGED:', r['path'])
print('  原始数据/固件/成稿改动数 =', changed)
