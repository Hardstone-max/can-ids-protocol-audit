# -*- coding: utf-8 -*-
"""v5 审计第 1 步：清点三份产出（docx / work md / outputs md）的状态与数字一致性。
只读，不修改任何文件。"""
import re, sys
from docx import Document
HERE = None
P = r'GPT61sol_20261108\v5_20261111'
DOCX = P + r'\outputs\manuscript_v5_IEEE_SensorsJournal_双栏_作者确认稿.docx'
MD_W = P + r'\work\ms_v5_revised.md'
MD_O = P + r'\outputs\manuscript_v5.md'
LOG = P + r'\outputs\CHANGE_LOG_v4_to_v5.md'


def docx_text(p):
    d = Document(p)
    paras = [x.text for x in d.paragraphs]
    tabs = []
    for ti, t in enumerate(d.tables):
        for r in t.rows:
            tabs.append((ti, ' | '.join(c.text.strip() for c in r.cells)))
    txt = '\n'.join(paras) + '\n' + '\n'.join(x[1] for x in tabs)
    return txt, d, paras, tabs


def md(p):
    return open(p, encoding='utf-8', errors='replace').read()


dt, d, paras, tabs = docx_text(DOCX)
mw, mo, lg = md(MD_W), md(MD_O), md(LOG)

print(f'docx: paras={len(paras)} tables={len(d.tables)} rows={len(tabs)} chars={len(dt)}')
print(f'work md: {len(mw)} chars | outputs md: {len(mo)} chars | change log: {len(lg)} chars')

VALUES = ['0.7795', '0.779468', '0.6274', '0.7780', '0.5382', '0.38%', '0.00%',
          '205/0/116/260', '209/11/112/249', '1 / 260', '0 / 260',
          '0.9992', '0.999224', '0.9677', '49.7', '33.83', '3,253', '0/3,253',
          '45.95', '51.40', '46.04', '2.76', '5.47', '5.50', '46-51', '46–51',
          '0.9818', '0.9082', '0.6731', '0.9108', '0.6105',
          '0.9974', '0.00007', '4.879', '0.999859', '0.999875',
          '1,756', '1,923', '2,016', '2,248', '45,072',
          '9 pages', '10 pages', 'McNemar', 'LOCO', 'calibration partition']
print('\n值 / docx / work_md / outputs_md / changelog')
for v in VALUES:
    print(f'{v:>15} | {dt.count(v):>3} | {mw.count(v):>3} | {mo.count(v):>3} | {lg.count(v):>3}')

print('\n--- docx 里的表标题行（前 3 行） ---')
seen = set()
for ti, line in tabs:
    if ti not in seen:
        print(f'T{ti}: {line[:120]}')
        seen.add(ti)

print('\n--- 三份文本里的 "Table I..VII" 出现 ---')
for v in ['Table I', 'Table II', 'Table III', 'Table IV', 'Table V', 'Table VI', 'Table VII']:
    print(f'{v:>10} | docx {dt.count(v)} | work {mw.count(v)} | out {mo.count(v)}')

print('\n--- 图引用 ---')
for v in ['Fig. 1', 'Fig. 2', 'Fig. 3', 'Fig. 4', 'Fig. 5', 'Fig. 6', 'Fig. 7']:
    print(f'{v:>8} | docx {dt.count(v)} | work {mw.count(v)} | out {mo.count(v)}')
