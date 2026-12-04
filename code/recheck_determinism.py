# -*- coding: utf-8 -*-
"""复核：把 A0/A1/A4 原样重跑，与已保存结果逐字段比对（确定性检查）。

用法：先备份旧 JSON，再跑三个脚本，最后比较关键指标。
"""
import json, os, shutil, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath

PY = r'E:\SCI\miniconda3\envs\canids\python.exe'
TARGETS = [
    ('a0', 'a0_repro.py', 'cascade_repro.json'),
    ('a1', 'a1_intact.py', 'a1_intact.json'),
    ('a4', 'a4_transfer.py', 'a4_transfer.json'),
]


def keys_of(d, prefix=''):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(keys_of(v, f'{prefix}{k}.'))
    elif isinstance(d, list):
        for i, v in enumerate(d):
            out.update(keys_of(v, f'{prefix}{i}.'))
    else:
        out[prefix[:-1]] = d
    return out


def num_close(a, b, tol=1e-9):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))
    return a == b


report = []
for eid, script, outname in TARGETS:
    src = outpath('out', eid, outname)
    bak = src + '.prev'
    shutil.copy(src, bak)
    logf = outpath('out', eid, f'recheck_{eid}.log')
    with open(logf, 'w') as f:
        r = subprocess.run([PY, os.path.join(HERE, script)], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        report.append((eid, 'RUN-FAILED', logf))
        continue
    old = json.load(open(bak, encoding='utf-8'))
    new = json.load(open(src, encoding='utf-8'))
    ko, kn = keys_of(old), keys_of(new)
    common = set(ko) & set(kn)
    diffs = [(k, ko[k], kn[k]) for k in common if not num_close(ko[k], kn[k])]
    report.append((eid, f'{len(common)} fields, {len(diffs)} differ', diffs[:5]))

for eid, status, extra in report:
    print(f'[{eid}] {status}')
    if isinstance(extra, list):
        for k, a, b in extra:
            print(f'   {k}: old={a} new={b}')
