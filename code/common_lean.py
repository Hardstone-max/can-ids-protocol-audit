# -*- coding: utf-8 -*-
"""A 组公共设施：只读加载 CH/OTIDS parquet，列裁剪 + 降位宽，避免 4.6M 行把内存打满。
数学部分一律复用 E:\\SCI\\CAN_IDS\\workspace\\prior_features.py，保证与旧脚本同源。
"""
import os, sys, json
import numpy as np
import pandas as pd

WORKSPACE = r'E:\SCI\CAN_IDS\workspace'
CH = r'E:\SCI\CAN_IDS\datasets\car_hacking_parquet'
OT = r'E:\SCI\CAN_IDS\datasets\otids_parquet'
RD = r'E:\SCI\CAN_IDS\datasets\road_parquet'
F8 = [f'd{i}' for i in range(8)]

if WORKSPACE not in sys.path:
    sys.path.insert(0, WORKSPACE)

_OUT = r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107\v5_supp_20261109'


def outpath(*parts):
    p = os.path.join(_OUT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def read_can(path, columns=None, cast=True):
    """读取 CAN parquet：只取需要的列，并把 id/d*/label 降到窄类型。"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    cols = columns or (['ts', 'id'] + F8 + ['label'])
    t = pq.read_table(path, columns=cols)
    if cast:
        fields = []
        for name in t.schema.names:
            if name == 'ts':
                new = pa.float64()
            elif name == 'id':
                new = pa.int32()
            elif name == 'label':
                new = pa.int8()
            elif name in F8:
                new = pa.uint8()
            else:
                new = t.schema.field(name).type
            fields.append(pa.field(name, new))
        t = t.cast(pa.schema(fields))
    df = t.to_pandas()
    return df


def labels_from(df):
    return df['label'].values.astype(np.int8)


def confusion(y, p):
    y = np.asarray(y).astype(int); p = np.asarray(p).astype(int)
    tp = int(((y == 1) & (p == 1)).sum()); fp = int(((y == 0) & (p == 1)).sum())
    fn = int(((y == 1) & (p == 0)).sum()); tn = int(((y == 0) & (p == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, pos=tp + fn, neg=tn + fp)


def metrics(y, p):
    c = confusion(y, p)
    tp, fp, fn, tn = c['tp'], c['fp'], c['fn'], c['tn']
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    fpr = fp / (fp + tn) if fp + tn else float('nan')
    return dict(F1=round(float(f1), 6), P=round(float(prec), 6), R=round(float(rec), 6),
                FPR=round(float(fpr), 8) if fpr == fpr else None, **c)


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    return path


def log(msg, path=None):
    line = f'[{pd.Timestamp.now().strftime("%H:%M:%S")}] {msg}'
    try:
        print(line, flush=True)
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or 'utf-8'
        print(line.encode(enc, 'replace').decode(enc, 'replace'), flush=True)
    if path:
        with open(path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')
