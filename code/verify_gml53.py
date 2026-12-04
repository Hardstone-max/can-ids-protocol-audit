# -*- coding: utf-8 -*-
"""GML53 修订验收：docx + md + S1 逐项检查。只读。"""
import re, sys
from docx import Document

P = r'GML53_20261111'
DOCX = P + r'\manuscript_v5_IEEE_SensorsJournal_双栏_作者确认稿.docx'
MD = P + r'\manuscript_v5.md'
S1 = P + r'\Supplementary_Audit_S1.md'

d = Document(DOCX)
paras = [p.text for p in d.paragraphs]
tabs = []
for ti, t in enumerate(d.tables):
    for r in t.rows:
        tabs.append((ti, ' | '.join(c.text.strip() for c in r.cells)))
dt = '\n'.join(paras) + '\n' + '\n'.join(x[1] for x in tabs)
md = open(MD, encoding='utf-8', errors='replace').read()
s1 = open(S1, encoding='utf-8', errors='replace').read()

def chk(name, txt, must, mustnot=()):
    ok = all(m in txt for m in must)
    bad = [m for m in mustnot if m in txt]
    print(f'{"PASS" if ok and not bad else "FAIL"} | {name:34s} | 缺={[m for m in must if m not in txt]} | 残留={bad}')
    return ok and not bad

print(f'docx paras={len(paras)} tables={len(d.tables)} chars={len(dt)} | md={len(md)} | S1={len(s1)}')
print('\n=== 必须/禁止 ===')
chk('A4 v2 数值', dt, ['0.7795', '0.6274', '0 / 260'], ['0.7780', '0.38%', '1 / 260'])
chk('A4 行标签', dt, ['Target calibration (v2)'], ['Target test-informed'])
chk('ROAD 指向 S1', dt, ['(Table S1)'])
chk('硬件 70% 对照', dt, ['45.95', '51.40', '46.04', '0.1 percentage'])
chk('S1 LOCO', s1, ['0.9082', '0.07'])
chk('HOTO purge 句', dt, ['Purging cross-block'])
chk('A4 purge 敏感性', dt, ['1/260', 'protocol-dependent'])
chk('风险上限句保留', dt, ['not a guaranteed 0.1%'])
chk('F103', dt, ['1,756', '40,976'])

print('\n=== 引用首现顺序 ===')
seen = []
for m in re.finditer(r'\[(\d{1,2})\]', dt):
    n = int(m.group(1))
    if 1 <= n <= 18 and n not in seen:
        seen.append(n)
print('docx:', seen, '| 单调1..18:', seen == list(range(1, 19)))

print('\n=== 表/图/公式 ===')
print('tables:', len(d.tables))
for ti, line in tabs:
    if ' | ' in line:
        pass
figs = re.findall(r'Fig\.\s*(\d)', dt)
print('figure refs:', sorted(set(figs)))
eqs = re.findall(r'\((\d{1,2})\)\s*$', dt, re.M)
print('equation-ish numbered lines:', eqs[:20])

print('\n=== 变更日志/验收记录文件 ===')
import os
for f in ['DOC_CHANGE_LOG.md', '验收记录.md']:
    print(f, os.path.getsize(os.path.join(P, f)))
