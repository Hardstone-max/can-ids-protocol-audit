# -*- coding: utf-8 -*-
"""prior_features.py — 周期结构先验特征模块（论文改进点一 V1.0）
协议：伪配置表仅从正常流量学习；窗口特征按段计算；7维/ID + 新ID 2维
"""
import numpy as np, pandas as pd
WIN = 1.0
F8 = [f'd{i}' for i in range(8)]
FEATS = ['cnt','rate_dev','imean','istd','pmean','rep','pdev']

def build_nominal(df_norm):
    """伪配置表：各ID标称周期(间隔中位数) + payload 均值画像"""
    d = df_norm.sort_values(['id','ts']).copy()
    d['dts'] = d.groupby('id')['ts'].diff()
    nom = d.loc[d.dts.notna()].groupby('id')['dts'].median().to_dict()
    pm = df_norm[F8+['id']].groupby('id').mean()
    return nom, pm

def benign_ids(nom, tmin=1e-4, tmax=10.0):
    return sorted(i for i,v in nom.items() if np.isfinite(v) and tmin<v<tmax and i!=0)

def segment_features(df, ids, nom, pmean_tbl, src='?', win=WIN):
    n = len(ids); idx = {i:k for k,i in enumerate(ids)}
    nom_arr = np.array([nom.get(i, np.inf) for i in ids], dtype=np.float64)
    b = (df.ts.values//win).astype(np.int64); T = int(b.max())+1
    isb = df.id.isin(idx).values
    d = df[isb]
    jd = d.id.map(idx).values.astype(np.int64)
    bj = (d.ts.values//win).astype(np.int64)*n + jd
    cnt = np.bincount(bj, minlength=T*n).reshape(T,n).astype(np.float32)
    ds = d.sort_values(['id','ts'])
    jd_ds = ds.id.map(idx).values.astype(np.int64)
    dts = ds.groupby('id')['ts'].diff().values
    m = ~np.isnan(dts)
    bj2 = (ds.ts.values[m]//win).astype(np.int64)*n + jd_ds[m]
    exp = dts[m]/np.maximum(nom_arr[jd_ds[m]],1e-6)
    c2 = np.bincount(bj2, minlength=T*n).reshape(T,n).astype(np.float32)
    s1 = np.bincount(bj2, weights=exp, minlength=T*n).reshape(T,n)
    s2 = np.bincount(bj2, weights=exp*exp, minlength=T*n).reshape(T,n)
    imean = np.where(c2>0, s1/np.maximum(c2,1), 0).astype(np.float32)
    istd  = np.where(c2>1, np.sqrt(np.maximum(s2/np.maximum(c2,1)-imean.astype(np.float64)**2,0)), 0).astype(np.float32)
    pay = d[F8].values.astype(np.float32)
    pmean = (np.bincount(bj, weights=pay.mean(axis=1), minlength=T*n).reshape(T,n)/np.maximum(cnt,1)).astype(np.float32)
    same = np.all(ds[F8].values[1:]==ds[F8].values[:-1], axis=1) & (jd_ds[1:]==jd_ds[:-1])
    bj3 = (ds.ts.values[1:]//win).astype(np.int64)*n + jd_ds[1:]
    rep = (np.bincount(bj3[same], minlength=T*n).reshape(T,n)/np.maximum(cnt,1)).astype(np.float32)
    pmv = pmean_tbl.reindex(ds.id.values).fillna(0).values
    dev = np.abs(ds[F8].values.astype(np.float32)-pmv).mean(axis=1)
    pdev = (np.bincount((ds.ts.values//win).astype(np.int64)*n+jd_ds, weights=dev, minlength=T*n).reshape(T,n)/np.maximum(cnt,1)).astype(np.float32)
    exp_cnt = (win/np.maximum(nom_arr[None,:],1e-6)).astype(np.float32)
    rate_dev = (np.abs(cnt-exp_cnt)/np.maximum(exp_cnt,1)).astype(np.float32)
    novel_cnt = np.bincount(b[~isb], minlength=T).astype(np.float32) if (~isb).any() else np.zeros(T, np.float32)
    novel_rate = (novel_cnt/np.maximum(cnt.sum(axis=1),1)).astype(np.float32)
    per_id = np.stack([cnt, rate_dev, imean, istd, pmean, rep, pdev], axis=2)
    X = np.concatenate([per_id.transpose(0,2,1).reshape(T,-1), novel_cnt[:,None], novel_rate[:,None]], axis=1)
    y = np.zeros(T, dtype=np.int8); np.maximum.at(y, b, df.label.values.astype(np.int8))
    wsrc = np.where(y==1, src, 'normal')
    return X, y, wsrc

def split_file(df, frac=0.5):
    d = df.sort_values('ts').reset_index(drop=True)
    d['ts'] = d['ts'] - d['ts'].min()
    cut = d.ts.quantile(frac)
    return d[d.ts<=cut].copy(), d[d.ts>cut].copy()
