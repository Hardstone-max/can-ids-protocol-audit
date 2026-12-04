# -*- coding: utf-8 -*-
"""C4 任务C：majority 数字来源核对（只读，不重跑）

正文（主稿 129 行）："Relabeling the same fixed T+RF decisions by majority produces
546 positives, F1 = 0.2911, FPR = 44.83%"
复算：只读 out/a1/a1_intact.json 的 intact_rf|T|cascade|maj（固定 cascade 决策在
maj 标签下的逐 capture 计数），pooled = 四 capture 相加，F1/FPR 由计数派生。
三项全对 → CONFIRMED；对不上 → 列实际值，不改正文。
"""
import os, sys, json, hashlib

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
V5 = os.path.abspath(os.path.join(HERE, '..', '..', '..'))   # out/c4_majority → out → GML → v5_supp
A1_JSON = os.path.join(V5, 'out', 'a1', 'a1_intact.json')
CAPS = ['dos', 'fuzzy', 'gear', 'rpm']
EXP = dict(pos=546, F1=0.2911, FPR=0.4483)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    a1 = json.load(open(A1_JSON, encoding='utf-8'))
    maj = a1['results']['intact_rf|T|cascade|maj']
    per = []
    tot = dict(pos=0, tp=0, fp=0, fn=0, tn=0)
    for c in CAPS:
        r = maj[c]
        row = dict(capture=c, pos=int(r['pos']), tp=int(r['tp']), fp=int(r['fp']),
                   fn=int(r['fn']), tn=int(r['tn']))
        per.append(row)
        for k in tot:
            tot[k] += row[k]
    tp, fp, fn, tn = tot['tp'], tot['fp'], tot['fn'], tot['tn']
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else float('nan')
    meas = dict(pos=tot['pos'], F1=round(f1, 4), FPR=round(fpr, 4))
    ok = (meas['pos'] == EXP['pos'] and abs(meas['F1'] - EXP['F1']) <= 5e-5
          and abs(meas['FPR'] - EXP['FPR']) <= 5e-5)

    L = ['# 任务 C：majority 数字来源核对（verify）', '',
         f'- 复算时间：源 = `out/a1/a1_intact.json`（只读），key = `intact_rf|T|cascade|maj`'
         f'（固定 T+RF cascade 决策，按 majority>50% 标签重算的逐 capture 计数）。',
         '- 复算式：pooled.pos = Σ pos(capture)；pooled.tp/fp/fn/tn 同理相加；'
         'F1 = 2PR/(P+R)，P = tp/(tp+fp)，R = tp/(tp+fn)，FPR = fp/(fp+tn)。', '',
         '| capture | pos | tp | fp | fn | tn |', '|---|---:|---:|---:|---:|---:|']
    for r in per:
        L.append(f"| {r['capture']} | {r['pos']} | {r['tp']} | {r['fp']} | {r['fn']} | {r['tn']} |")
    L.append(f"| **pooled** | {tot['pos']} | {tp} | {fp} | {fn} | {tn} |")
    L += ['', '## 与正文对照', '',
          '| 项 | 复算 | 正文 | 一致？ |', '|---|---:|---:|---|',
          f"| positives | {meas['pos']} | 546 | {'✅' if meas['pos'] == EXP['pos'] else '❌'} |",
          f"| F1 | {f1:.6f} → {meas['F1']} | 0.2911 | {'✅' if abs(meas['F1'] - EXP['F1']) <= 5e-5 else '❌'} |",
          f"| FPR | {fpr:.6f} → {meas['FPR']}（{fpr * 100:.2f}%） | 44.83% | {'✅' if abs(meas['FPR'] - EXP['FPR']) <= 5e-5 else '❌'} |",
          '',
          f'**结论：{"CONFIRMED" if ok else "MISMATCH（见上表实际值，未改正文）"}**。'
          '固定 cascade 决策在 majority 标签下：全部 546 个 majority 正类桶都被判为攻击'
          f'（tp={tp}=pos、fn=0），同时 {fp} 个 majority 负类桶被误报（FPR {fpr * 100:.2f}%）——'
          '"relabeling 不改变决策，只改变标签口径"的语义与这三个数自洽。',
          '',
          f'- 源文件 sha256: `{sha256_file(A1_JSON)}`',
          '- 本核对只读已有 JSON，未重跑任何实验。']
    with open(os.path.join(HERE, 'verify.md'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(L) + '\n')
    print(('CONFIRMED' if ok else 'MISMATCH') + f": pos={meas['pos']} F1={f1:.6f} FPR={fpr:.6f}")
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    main()
