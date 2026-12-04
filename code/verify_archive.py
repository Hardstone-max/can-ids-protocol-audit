# -*- coding: utf-8 -*-
"""归档完整性核对：源目录 vs 归档（02 快照 / 03 证据 / 01 投稿文件）。"""
import hashlib, os, sys

SRC = sys.argv[1] if len(sys.argv) > 1 else r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107'
ARC = sys.argv[2] if len(sys.argv) > 2 else r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\CAN-IDS_SCI交接_20261020\首篇SCI投稿前修订润色打包归档_20261113'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def tree(root):
    d = {}
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            d[os.path.relpath(p, root)] = (os.path.getsize(p), sha(p))
    return d


src = tree(SRC)
arc02 = tree(os.path.join(ARC, '02_完整过程快照'))
arc03 = tree(os.path.join(ARC, '03_证据_数据_代码'))
arc01 = tree(os.path.join(ARC, '01_现行投稿文件'))

print('源文件数:', len(src))
print('02 快照:', len(arc02), '| 03 证据:', len(arc03), '| 01 投稿:', len(arc01))

# 1) 02 应等于 源 减去 v5_supp_20261109（另加 README_本目录说明.md）
src_no_supp = {k: v for k, v in src.items() if not k.startswith('v5_supp_20261109\\')}
missing02 = [k for k in src_no_supp if k not in arc02]
diff02 = [k for k in src_no_supp if k in arc02 and arc02[k] != src_no_supp[k]]
extra02 = [k for k in arc02 if k not in src_no_supp]
print('\n[02] 缺:', len(missing02), '差异:', len(diff02), '多出:', len(extra02))
for k in missing02[:10]: print('  MISS', k)
for k in diff02[:10]: print('  DIFF', k)
for k in extra02[:10]: print('  EXTRA', k)

# 2) 03 应等于 源 v5_supp
src_supp = {k[len('v5_supp_20261109\\'):]: v for k, v in src.items() if k.startswith('v5_supp_20261109\\')}
missing03 = [k for k in src_supp if k not in arc03]
diff03 = [k for k in src_supp if k in arc03 and arc03[k] != src_supp[k]]
extra03 = [k for k in arc03 if k not in src_supp]
print('\n[03] 缺:', len(missing03), '差异:', len(diff03), '多出:', len(extra03))
for k in missing03[:10]: print('  MISS', k)
for k in diff03[:10]: print('  DIFF', k)
for k in extra03[:10]: print('  EXTRA', k)

# 3) 01 关键文件与源对应
pairs = {
    'manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.docx': r'GML53_20261111\manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.docx',
    'manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.pdf': r'GML53_20261111\manuscript_v6_IEEE_SensorsJournal_双栏_作者确认稿.pdf',
    'manuscript_v6.md': r'GML53_20261111\manuscript_v6.md',
    'Supplementary_Audit_S1.md': r'GML53_20261111\Supplementary_Audit_S1.md',
    'CoverLetter_JSEN_投稿信_草稿.md': r'GML53_20261111\CoverLetter_JSEN_投稿信_草稿.md',
}
print('\n[01] 关键文件:')
bad = 0
for a, s in pairs.items():
    ok = a in arc01 and s in src and arc01[a] == src[s]
    if not ok: bad += 1
    print(('  OK   ' if ok else '  BAD  ') + a)
# figs_v4
src_figs = {k: v for k, v in src.items() if k.startswith('图件\\figs_v4\\')}
arc_figs = {k[len('figs_v4\\'):]: v for k, v in arc01.items() if k.startswith('figs_v4\\')}
fmiss = [k for k in src_figs if k[len('图件\\figs_v4\\'):] not in arc_figs]
fdiff = [k for k in src_figs if k[len('图件\\figs_v4\\'):] in arc_figs and arc_figs[k[len('图件\\figs_v4\\'):]] != src_figs[k]]
print('  figs_v4: 源', len(src_figs), '归档', len(arc_figs), '缺', len(fmiss), '差异', len(fdiff))

# 4) 空文件检查
empty = [k for k, v in arc02.items() if v[0] == 0] + [k for k, v in arc03.items() if v[0] == 0]
print('\n零字节文件:', len(empty), empty[:5])
print('\n结论:', 'PASS' if not (missing02 or diff02 or missing03 or diff03 or fmiss or fdiff or bad) else 'HAS ISSUES')
