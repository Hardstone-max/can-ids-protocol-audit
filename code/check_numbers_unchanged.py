# -*- coding: utf-8 -*-
"""数字保全校验：比较两个版本（docx 或 md），列出被增/删/改的数字。
用于润色前后：润色只许改句子，不许改数字。

用法：
  python check_numbers_unchanged.py <old.docx|old.md> <new.docx|new.md>
输出：
  - 只在旧版出现的数字（疑似被删/改）
  - 只在新版出现的数字（疑似被加/改）
  - 完全一致则 PASS
"""
import re, sys, collections

NUM = re.compile(r'(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?')


def read(p):
    if 'docx' in p.lower():
        from docx import Document
        d = Document(p)
        t = '\n'.join(x.text for x in d.paragraphs)
        for tb in d.tables:
            for r in tb.rows:
                t += '\n' + ' | '.join(c.text for c in r.cells)
        return t
    return open(p, encoding='utf-8', errors='replace').read()


def norm(tok):
    return tok.rstrip('%').replace(',', '')


def main():
    a, b = sys.argv[1], sys.argv[2]
    ta, tb = read(a), read(b)
    ca = collections.Counter(norm(m.group(0)) for m in NUM.finditer(ta))
    cb = collections.Counter(norm(m.group(0)) for m in NUM.finditer(tb))
    only_a = ca - cb
    only_b = cb - ca
    print(f'旧: {a}  数字个数={sum(ca.values())}  去重={len(ca)}')
    print(f'新: {b}  数字个数={sum(cb.values())}  去重={len(cb)}')
    if not only_a and not only_b:
        print('PASS：数字集合完全一致')
        return
    print(f'\n仅在旧版（-{sum(only_a.values())}）:')
    for k, v in sorted(only_a.items()):
        print(f'  -{k}  ×{v}')
    print(f'\n仅在新版（+{sum(only_b.values())}）:')
    for k, v in sorted(only_b.items()):
        print(f'  +{k}  ×{v}')
    print('\nFAIL：存在数字差异，需逐条确认是否为有意修改')


if __name__ == '__main__':
    main()
