# -*- coding: utf-8 -*-
"""汇总 b1 目录下所有回放 JSON 成一张表，给 GPT 直接用。"""
import glob, json, os, sys
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath

rows = []
for p in sorted(glob.glob(outpath('out', 'b1', 'b1_*.json'))):
    if 'build' in os.path.basename(p) or 'env' in os.path.basename(p):
        continue
    d = json.load(open(p, encoding='utf-8'))
    if 'frames' not in d:
        continue
    rows.append(dict(tag=d.get('tag'), dataset=d.get('dataset'), filter=d.get('filter'),
                     start=d.get('start'), dur=d.get('dur'), rate=d.get('rate'),
                     frames=d.get('frames'), received=d.get('rx_delta'), alarms=d.get('anom_delta'),
                     loss=d.get('loss'), achieved_fps=d.get('achieved_fps'),
                     alarm_rate=d.get('fpr'), wall_s=d.get('wall_s')))
df = pd.DataFrame(rows)
csv = outpath('out', 'b1', 'b1_summary.csv')
df.to_csv(csv, index=False, encoding='utf-8-sig')
print(df.to_string(index=False))
print('saved', csv, len(df))
