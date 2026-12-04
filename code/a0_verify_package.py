# -*- coding: utf-8 -*-
"""A0.3 交接包完整性核验：按包内 00_MANIFEST_sha256.txt 逐条复算，
并与 E 盘运行目录的同一文件做交叉比对。"""
import hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common_lean import outpath, jdump

PKG = r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\CAN-IDS_SCI交接_20261020\GML53F_20261105'
MAN = os.path.join(PKG, '00_MANIFEST_sha256.txt')


def sha(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(chunk), b''):
            h.update(b)
    return h.hexdigest()


pat = re.compile(r'^([0-9a-f]{64})\s+(.+?)\s+(\d+)\s*bytes')
rows, bad = [], []
with open(MAN, encoding='utf-8') as f:
    for line in f:
        m = pat.match(line.strip())
        if not m:
            continue
        h, rel, size = m.group(1), m.group(2).strip(), int(m.group(3))
        p = os.path.join(PKG, rel.replace('/', os.sep))
        if not os.path.exists(p):
            rows.append(dict(path=rel, status='MISSING', size=size)); bad.append(rel); continue
        ok_size = os.path.getsize(p) == size
        got = sha(p)
        ok = (got == h) and ok_size
        rows.append(dict(path=rel, status='ok' if ok else 'MISMATCH', size=size,
                         manifest_hash=h, actual_hash=got))
        if not ok:
            bad.append(rel)

print(f'manifest 条目: {len(rows)}  通过: {len(rows)-len(bad)}  异常: {len(bad)}')
for r in rows:
    if r['status'] != 'ok':
        print('  ', r['status'], r['path'])

# 与 E 盘同源文件交叉比对
pairs = [
    ('05_试验数据/paper1_replay_logged_20261105.json', r'E:\SCI\CAN_IDS\runs\paper1_replay_logged_20261105.json'),
    ('05_试验数据/paper1_replay_f103_20261105.json', r'E:\SCI\CAN_IDS\runs\paper1_replay_f103_20261105.json'),
    ('06_固件源/main_can_logged.c', r'E:\SCI\CAN_IDS\deployment_mcu\main_can_logged.c'),
    ('06_固件源/main_can_f103.c', r'E:\SCI\CAN_IDS\deployment_mcu\main_can_f103.c'),
]
x = []
for rel, other in pairs:
    a = os.path.join(PKG, rel.replace('/', os.sep))
    st = 'MISSING'
    if os.path.exists(a) and os.path.exists(other):
        st = 'SAME' if sha(a) == sha(other) else 'DIFF'
    x.append(dict(package=rel, runtime=other, status=st))
    print(f'  交叉: {st:6s} {rel}')

jdump(dict(manifest_entries=len(rows), failed=bad, cross_check=x,
           rows=[r for r in rows if r['status'] != 'ok']),
      outpath('data', 'a0_package_verify.json'))
print('saved', outpath('data', 'a0_package_verify.json'))
