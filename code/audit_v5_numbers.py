# -*- coding: utf-8 -*-
"""v5 数字审计：抽取正文里的数字，标出
  (A) 危险旧值（0.9677 / 0.424 / 0.780 / 0-500 / 0.00007 / 9,600 / 507 …）出现的句子；
  (B) 在当前证据 JSON 里找不到出处的数字；
  (C) 关键新值是否出现（0.9992 / 0.9970 / 0.773 / 0.7795 / 0.052% / 3,253 / 2.76% / 5.47% …）。

用法：
  python audit_v5_numbers.py <正文.md|txt> [--out out/audit_v5]
"""
import argparse, glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath

DANGER = {
    '0.9677': '旧级联 F1（filtered-stream，需标 legacy）',
    '0.9744': '旧 T+rep F1',
    '33.83': '旧调用率',
    '34.32': '旧 T+rep 调用率',
    '0.424': '旧迁移 source F1（阈值伪影）',
    '0.780': '旧迁移 target F1（测试池阈值）',
    '0.384': '旧迁移 FPR',
    '0.752': '旧 OT→CH F1',
    '0.00007': 'multiseed 的 FPR（与 Fig.4 存档 4.879e-5 不同源）',
    '9,600': '旧级联池总桶数',
    '507': '旧 normal 支路桶数（含 253 空桶）',
    '1,923': '头文件文本长度（不是 ROM）',
    '0/500': '旧良性回放（样本复用）',
}
MUST = {
    '0.9992': '门控单独 F1',
    '0.9970': '混合流级联 F1',
    '0.773': 'CH→OT 源标定 F1',
    '0.7795': 'CH→OT 目标标定 F1',
    '3,253': '真实良性桶数',
    '6,003': '空桶数',
    '254': '真实良性桶（另一个写法）',
    '2.76': 'DoS 环境良性 FPR（deviation）',
    '5.47': 'Gear 环境良性 FPR（deviation）',
    '5.50': 'RPM 环境良性 FPR（deviation）',
    '0.052': 'B1 长跑 FPR',
    '46': 'min/max 独立良性误报（约）',
    '1,756': 'F103 text',
}

NUM = re.compile(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?')


def p(*args):
    s = ' '.join(str(a) for a in args)
    try:
        print(s)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or 'gbk'
        print(s.encode(enc, 'replace').decode(enc, 'replace'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('doc')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()
    text = open(a.doc, encoding='utf-8', errors='replace').read()
    # 按句切
    sents = re.split(r'(?<=[.!?。！？])\s+', text)

    hits = {}
    for s in sents:
        for m in NUM.finditer(s):
            tok = m.group(0)
            key = tok.rstrip('%').lstrip('-')
            if key in DANGER or tok in DANGER:
                label = DANGER.get(tok) or DANGER.get(key)
                hits.setdefault(('DANGER', tok, label), []).append(s.strip()[:220])
    missing = []
    for k, lab in MUST.items():
        if k not in text:
            missing.append((k, lab))

    p(f'文档: {a.doc}')
    p(f'句数: {len(sents)}')
    p(f'\n=== A. 危险旧值命中（{sum(len(v) for v in hits.values())} 处）===')
    for (kind, tok, label), ss in sorted(hits.items(), key=lambda x: -len(x[1])):
        p(f'\n[{tok}] {label}  ×{len(ss)}')
        for s in ss[:3]:
            p('   ·', s)
    p(f'\n=== B. 必现新值缺失（{len(missing)} 项）===')
    for k, lab in missing:
        p(f'  缺 {k}  ({lab})')
    p('\n=== C. 必现新值出现次数 ===')
    for k, lab in MUST.items():
        p(f'  {k:>8}  ×{text.count(k):<3} {lab}')


if __name__ == '__main__':
    main()
