# -*- coding: utf-8 -*-
"""回单对账：把回单引用的关键数字从原始 JSON 重新取一遍，打印成对照表。"""
import glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath

def load(p):
    return json.load(open(p, encoding='utf-8'))

print('== A0 级联复现 ==')
a0 = load(outpath('out', 'a0', 'cascade_repro.json'))
for m in ['T', 'T+rep']:
    r = a0[m]
    print(f'  {m}: F1={r["F1"]} call={r["call_rate"]*100:.2f}% TP={r["tp"]} FP={r["fp"]} FN={r["fn"]} TN={r["tn"]}')

print('== A1 混合流 ==')
a1 = load(outpath('out', 'a1', 'a1_intact.json'))
for k in ['intact_rf|T|cascade|any', 'intact_rf|T|gate_only|any', 'legacy_rf|T|cascade|any', 'intact_rf|T+rep|cascade|any']:
    per = a1['results'][k]
    ch = [per[c] for c in ['dos', 'fuzzy', 'gear', 'rpm']]
    tp = sum(x['tp'] for x in ch); fp = sum(x['fp'] for x in ch)
    fn = sum(x['fn'] for x in ch); tn = sum(x['tn'] for x in ch)
    F1 = 2 * tp / (2 * tp + fp + fn)
    print(f'  {k}: F1={F1:.4f} TP={tp} FP={fp} FN={fn} TN={tn}')

print('== A2 PTQ ==')
a2 = load(outpath('out', 'a2', 'a2_ptq.json'))
for k, v in a2['results'].items():
    print(f'  {k}: F1={v["F1"]} FPR={v["FPR"]} FP={v["fp"]} FN={v["fn"]} p={v.get("mcnemar_p")}')

print('== A3 baselines ==')
a3 = load(outpath('out', 'a3', 'a3_baselines.json'))
for r in a3['ch_test']:
    print(f'  {r["featset"]}: F1={r["F1"]} FPR={r["FPR"]} FP={r["fp"]} FN={r["fn"]}')
for r in a3['benign_B']:
    print(f'  benignB {r["featset"]}: FP={r["fp"]}/{r["n"]}')

print('== A4 迁移 ==')
a4 = load(outpath('out', 'a4', 'a4_transfer.json'))
for k, v in a4['rows'].items():
    print(f'  {k}: F1={v["F1"]} P={v["P"]} R={v["R"]} FPR={v["FPR"]} thr={v["threshold"]} neg={v["tn"]+v["fp"]}')

print('== A6 资源 ==')
a6 = load(outpath('out', 'a6', 'a6_resources.json'))
for r in a6['table']:
    print(f'  {r["build"]}: text={r["flash_text"]} code={r["code_only"]} vec={r["vectors"]} bss={r["ram_static"]} stack={r["stack"]}')

print('== A8 严格非空 ==')
a8 = load(outpath('out', 'a8', 'a8_nonempty.json'))
for lib in ['CH', 'OTIDS']:
    for tag in ['all_buckets', 'nonempty']:
        r = a8[lib][tag]
        print(f'  {lib}/{tag}: F1={r["F1"]} FPR={r["FPR"]} TN={r["tn"]}')

print('== B1/B2/B3 ==')
for tag in ['b1_full_v2', 'b2_dos_atk', 'b2_dos_ben', 'b2_gear_atk', 'b2_gear_ben', 'b2_rpm_atk', 'b2_rpm_ben',
            'mm_dos_ben', 'mm_gear_ben', 'mm_rpm_ben', 'rep_gear_ben', 'rep_normal_85']:
    p = outpath('out', 'b1', f'b1_{tag}.json')
    if os.path.exists(p):
        d = load(p)
        print(f'  {tag}: sent={d["frames"]} recv={d["rx_delta"]} anom={d["anom_delta"]} rate={d["fpr"]} loss={d["loss"]}')
b3 = load(outpath('out', 'b3', 'b3_result.json'))
print(f'  B3: n={b3["n_compared"]} id_mismatch={b3["id_mismatch"]} verdict_mismatch={b3["verdict_mismatch"]} rate={b3["mismatch_rate"]}')
