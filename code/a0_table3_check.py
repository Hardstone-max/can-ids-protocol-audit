# -*- coding: utf-8 -*-
"""A0.4：Table III 的存档分数复核（ROC AUC、TPR@FPR、v3 指标）"""
import os, sys, json
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, confusion_matrix
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common_lean import WORKSPACE, outpath, metrics, jdump

out = {}
s = np.load(os.path.join(WORKSPACE, 'cnn_v4_scores.npy'))
si = np.load(os.path.join(WORKSPACE, 'cnn_v4_int8_scores.npy'))
y = np.load(os.path.join(WORKSPACE, 'cnn_v4_labels.npy'))
h = float(np.load(os.path.join(WORKSPACE, 'cnn_v4_h.npy'))[0])
_m = metrics(y, (s > h).astype(int)); _m.pop('pos', None); _m.pop('neg', None)
out['v4_float'] = dict(n=int(len(y)), pos=int(y.sum()), auc=float(roc_auc_score(y, s)),
                       threshold=h, **_m)
out['v4_int8'] = dict(auc=float(roc_auc_score(y, si)))
fpr, tpr, thr = roc_curve(y, s)
i = np.searchsorted(fpr, 1e-3, side='right') - 1
out['v4_float']['tpr_at_fpr_le_1e-3'] = float(tpr[max(i, 0)])
fpr, tpr, thr = roc_curve(y, si)
i = np.searchsorted(fpr, 1e-3, side='right') - 1
out['v4_int8']['tpr_at_fpr_le_1e-3'] = float(tpr[max(i, 0)])

# v3
s3 = np.load(os.path.join(WORKSPACE, 'cnn_v3_scores.npy'))
y3 = np.load(os.path.join(WORKSPACE, 'cnn_v3_labels.npy'))
out['v3'] = dict(n=int(len(y3)), pos=int(y3.sum()), auc=float(roc_auc_score(y3, s3)))
best = None
for th in np.unique(s3)[::max(1, len(np.unique(s3)) // 2000)]:
    p = (s3 > th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y3, p).ravel()
    f = f1_score(y3, p)
    if best is None or f > best[0]:
        best = (f, th, fp / max(fp + tn, 1), int(fp), int(fn))
out['v3'].update(best_f1=best[0], best_threshold=float(best[1]), fpr_at_best=best[2], fp=best[3], fn=best[4])
out['v3'].update(metrics(y3, (s3 > 0.5).astype(int)))
jdump(out, outpath('out', 'a0', 'table3_archive_check.json'))
print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
