# -*- coding: utf-8 -*-
"""为归档目录生成 manifest（sha256）与 stats，并核对关键成品与源目录一致。"""
import csv, hashlib, os, sys, json

ROOT = sys.argv[1] if len(sys.argv) > 1 else r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\CAN-IDS_SCI交接_20261020\首篇SCI投稿前修订润色打包归档_20261113'
SRC = sys.argv[2] if len(sys.argv) > 2 else r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107'


def sha(p, buf=1 << 20):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(buf), b''):
            h.update(b)
    return h.hexdigest()


rows = []
for dp, dn, fn in os.walk(ROOT):
    if os.path.basename(dp).startswith('99_'):
        continue
    for f in fn:
        p = os.path.join(dp, f)
        rel = os.path.relpath(p, ROOT)
        try:
            rows.append((rel, os.path.getsize(p), sha(p)))
        except OSError as e:
            rows.append((rel, -1, 'ERR:' + str(e)))
rows.sort()

out = os.path.join(ROOT, '99_校验', 'manifest_sha256.csv')
with open(out, 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.writer(f)
    w.writerow(['relpath', 'bytes', 'sha256'])
    w.writerows(rows)

# stats
per = {}
for rel, size, _ in rows:
    top = rel.split(os.sep)[0]
    if os.sep not in rel:
        top = '(root)'
    c, s = per.get(top, (0, 0))
    per[top] = (c + 1, s + max(size, 0))
lines = ['# 归档统计', '', '归档根：`%s`' % ROOT, '', '| 目录 | 文件数 | MB |', '|---|---:|---:|']
for k in sorted(per):
    c, s = per[k]
    lines.append('| %s | %d | %.1f |' % (k, c, s / 1048576))
tc = sum(v[0] for v in per.values())
ts = sum(v[1] for v in per.values())
lines += ['| **合计** | **%d** | **%.1f** |' % (tc, ts / 1048576), '', '## 关键成品核对（归档 vs 源目录）', '', '| 文件 | 归档 SHA256(16) | 源 SHA256(16) | 一致 |', '|---|---|---|---|']
checks = [
    ('01_现行投稿文件/manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.docx', r'GML53_20261111/manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.docx'),
    ('01_现行投稿文件/manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.pdf', r'GML53_20261111/manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.pdf'),
    ('01_现行投稿文件/manuscript_v6.md', r'GML53_20261111/manuscript_v6.md'),
    ('01_现行投稿文件/Supplementary_Audit_S1.md', r'GML53_20261111/Supplementary_Audit_S1.md'),
    ('01_现行投稿文件/CoverLetter_JSEN_投稿信_草稿.md', r'GML53_20261111/CoverLetter_JSEN_投稿信_草稿.md'),
    ('01_现行投稿文件/figs_v4/Fig02_populations.png', r'图件/figs_v4/Fig02_populations.png'),
    ('01_现行投稿文件/figs_v4/Fig06_resource_ledger.png', r'图件/figs_v4/Fig06_resource_ledger.png'),
]
for rel, src_rel in checks:
    a = os.path.join(ROOT, rel)
    b = os.path.join(SRC, src_rel.replace('/', os.sep))
    ha = sha(a)[:16] if os.path.exists(a) else 'MISSING'
    hb = sha(b)[:16] if os.path.exists(b) else 'MISSING'
    lines.append('| `%s` | %s | %s | %s |' % (os.path.basename(rel), ha, hb, 'OK' if ha == hb and ha != 'MISSING' else 'DIFF'))
lines += ['', '> manifest 统计不含 99_校验 自身；含本目录 2 个文件，归档共 %d 个文件、约 %.1f MB。' % (len(rows)+2, (ts/1048576)+0.02), '', '生成时间：由 archive_manifest.py 生成；manifest 共 %d 行。' % len(rows)]
with open(os.path.join(ROOT, '99_校验', 'archive_stats.md'), 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('manifest rows:', len(rows))
print('stats written')
