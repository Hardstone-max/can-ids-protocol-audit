# -*- coding: utf-8 -*-
"""C4 任务A-2：a2_manifest.json（PTQ 索引级落盘）

不重跑 a2 的窗口构造与打分（已有 out/a2/labels.npy、sf_te.npy、si_te_A.npy、sj_te_B.npy），
只补"索引级"元数据并绑定哈希：
- state_dict（E:\\SCI\\deployment\\cmsis\\cnn_v4_state.pt）SHA256（只读）
- 四个 npy 的 SHA256
- 三个阈值（float / int8A / int8B，取自 a2_ptq.json 并用现有 npy 复核指标）
- 校准索引：cal_A = va 前 4000 窗（描述）；cal_B = 训练良性段 stride-6 均匀 4000 窗的
  **帧索引数组**——按 a2_ptq.py 的 rng 消耗序（default_rng(0)，先 choice(idxs_tr,20000) 丢弃，
  再 step=max(1,len//8000)，cb=idxs_tr[::step][:4000]）逐位重算
- n va/te/pos（自 a2_ptq.json）
- 验收：float F1=0.9974 / FPR=4.879e-05；INT8 重标(val) F1=0.9975（int8A_recal）；
  int8B_recal F1 亦应 0.9975（回单 §3.3）

纪律：n_jobs=1；只读 E:\\SCI 与 out/a2；只写 out/c4_indices。
"""
import os, sys, json, time, gc, hashlib, platform

sys.dont_write_bytecode = True
sys.stdout.reconfigure(encoding='utf-8')

HERE = os.path.dirname(os.path.abspath(__file__))
GML = os.path.abspath(os.path.join(HERE, '..', '..'))
V5 = os.path.abspath(os.path.join(GML, '..'))
CODE = os.path.join(V5, 'code')
sys.path.insert(0, CODE)

from common_lean import WORKSPACE, CH, read_can, metrics, log  # noqa: E402
sys.path.insert(0, WORKSPACE)
from prior_features import build_nominal, benign_ids  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

STATE = r'E:\SCI\deployment\cmsis\cnn_v4_state.pt'
A2 = os.path.join(V5, 'out', 'a2')
OUTDIR = HERE
LOGP = os.path.join(OUTDIR, 'run.log')
L = 64

EXP = dict(float_F1=0.9974, float_FPR=4.879e-05, int8A_recal_F1=0.9975, int8B_recal_F1=0.9975)


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    with open(LOGP, 'a', encoding='utf-8') as f:
        f.write(f"\n===== session {pd.Timestamp.now().isoformat(timespec='seconds')} (c4_a2_manifest) =====\n")

    def log(msg, path=None):
        line = f'[{pd.Timestamp.now().strftime("%H:%M:%S")}] {msg}'
        print(line, flush=True)
        with open(LOGP, 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    log('C4-A2 manifest：state hash / 校准索引 / 阈值绑定（不重打分）', LOGP)

    # ---- 已有产物哈希 ----
    npy = {}
    for name in ['labels.npy', 'sf_te.npy', 'si_te_A.npy', 'sj_te_B.npy']:
        p = os.path.join(A2, name)
        npy[name] = dict(sha256=sha256_file(p), size=os.path.getsize(p))
        log(f'  {name}: {npy[name]["size"]} B sha={npy[name]["sha256"][:16]}…', LOGP)
    state_sha = sha256_file(STATE)
    log(f'  state_dict: {STATE} sha={state_sha[:16]}…', LOGP)

    labels = np.load(os.path.join(A2, 'labels.npy'))
    sf_te = np.load(os.path.join(A2, 'sf_te.npy'))
    si_te_A = np.load(os.path.join(A2, 'si_te_A.npy'))
    sj_te_B = np.load(os.path.join(A2, 'sj_te_B.npy'))
    a2j = json.load(open(os.path.join(A2, 'a2_ptq.json'), encoding='utf-8'))
    th = a2j['thresholds']
    log(f"  a2 阈值: float={th['float']:.6f} int8A={th['int8A']:.6f} int8B={th['int8B']:.6f}", LOGP)

    # ---- 用现有 npy 复核指标（= 验收） ----
    yte = labels
    res_check = {}
    for name, sc, key in [('float', sf_te, 'float'), ('int8A_recal', si_te_A, 'int8A'),
                          ('int8B_recal', sj_te_B, 'int8B')]:
        m = metrics(yte, (sc > th[key]).astype(int))
        res_check[name] = dict(F1=m['F1'], FPR=m['FPR'], tp=m['tp'], fp=m['fp'], fn=m['fn'], tn=m['tn'])
        log(f'  复核 [{name}]: F1={m["F1"]} FPR={m["FPR"]} (tp={m["tp"]} fp={m["fp"]} fn={m["fn"]} tn={m["tn"]})', LOGP)
    chk_float = (abs(res_check['float']['F1'] - EXP['float_F1']) <= 5e-5
                 and abs(res_check['float']['FPR'] - EXP['float_FPR']) <= 1e-8)
    chk_a = abs(round(res_check['int8A_recal']['F1'], 4) - EXP['int8A_recal_F1']) <= 5e-5
    chk_b = abs(round(res_check['int8B_recal']['F1'], 4) - EXP['int8B_recal_F1']) <= 5e-5
    all_ok = bool(chk_float and chk_a and chk_b)
    log(f'  验收: float(0.9974/4.879e-05) {"PASS" if chk_float else "FAIL"}; '
        f'int8A_recal(0.9975) {"PASS" if chk_a else "FAIL"}; int8B_recal(0.9975) {"PASS" if chk_b else "FAIL"} '
        f'→ {"ALL PASS" if all_ok else "FAIL"}', LOGP)

    # ---- cal_B 索引逐位重算（a2 的 rng 消耗序） ----
    nrm = read_can(os.path.join(CH, 'normal.parquet'))
    nrm['ts'] -= nrm['ts'].min()
    q1, q2 = float(nrm.ts.quantile(0.5)), float(nrm.ts.quantile(0.75))
    nTR = nrm[nrm.ts <= q1]
    nom, pmt = build_nominal(nTR)
    ids = benign_ids(nom)
    n = len(ids); C = n * 3 + 2
    assert C == 83
    F8 = [f'd{i}' for i in range(8)]

    # frame_features（与 a2_ptq.py 逐行一致——只需其长度与 rng 序，不落盘特征阵）
    d = nTR.sort_values('ts').reset_index(drop=True)
    N = len(d)
    jd = d['id'].map({i: k for k, i in enumerate(ids)}).values
    known = ~np.isnan(jd)
    ki = np.where(known)[0]; kj = jd[ki].astype(np.int64)
    X = np.zeros((N, C), dtype=np.float32)
    X[ki, kj * 3] = 1.0
    dts = d.groupby('id')['ts'].diff().values
    dv = dts[ki]
    nomj = np.array([nom.get(i_, np.inf) for i_ in d.id.values[ki]], dtype=np.float32)
    valid = np.isfinite(nomj) & (dv > 0)
    X[ki[valid], kj[valid] * 3 + 1] = np.clip(dv[valid] / nomj[valid], 0, 20)
    pmv = pmt.reindex(d.id.values).fillna(0).values
    X[ki, kj * 3 + 2] = np.abs(d[F8].values.astype(np.float32)[ki] - pmv[ki]).mean(axis=1)
    X[~known, n * 3] = 1.0
    X[:, n * 3 + 1] = pd.Series(np.where(known, 0.0, 1.0)).ewm(alpha=0.1).mean().values
    del nrm; gc.collect()
    log(f'  nTR 帧={N}（frame_features 重算完成）', LOGP)

    rng = np.random.default_rng(0)
    idxs_tr = np.arange(L - 1, N, 6)
    consumed = None
    if len(idxs_tr) > 20000:
        consumed = rng.choice(idxs_tr, 20000, replace=False)   # 与 cnn_v4/a2 同序消耗 rng（结果弃用）
    step = max(1, len(idxs_tr) // 8000)
    cb = idxs_tr[::step][:4000]
    log(f'  cal_B: idxs_tr={len(idxs_tr)} (>20000: {len(idxs_tr) > 20000}) step={step} cb={len(cb)} 窗', LOGP)

    manifest = dict(
        task='C4-A2 PTQ 索引级落盘（任务单4 2026-11-11）',
        generated_at=pd.Timestamp.now().isoformat(timespec='seconds'),
        env=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
        state_dict=dict(path=STATE, sha256=state_sha),
        arrays=npy,
        thresholds=a2j['thresholds'],
        calibration=dict(
            cal_A=dict(description='validation 段前 4000 窗（窗口序 = a2 构造序，索引 0..3999）',
                       n_va=int(a2j['n']['va'])),
            cal_B=dict(description='训练良性段 stride-6 窗均匀取样 4000（帧索引，0-based；'
                                   'rng=default_rng(0)，先 choice(idxs_tr,20000) 丢弃，step=max(1,len//8000)）',
                       n_train_frames=int(N), n_idxs_tr=int(len(idxs_tr)),
                       discarded_choice_len=int(len(consumed)) if consumed is not None else 0,
                       step=int(step), frame_indices=[int(x) for x in cb])),
        n=dict(va=int(a2j['n']['va']), te=int(a2j['n']['te']), pos=int(a2j['n']['pos'])),
        verify=res_check,
        acceptance=dict(float_F1_pass=bool(chk_float), int8A_recal_pass=bool(chk_a),
                        int8B_recal_pass=bool(chk_b), passed=all_ok),
        note='逐窗分数已在 out/a2/*.npy（本 manifest 绑定其哈希）；本脚本未重新打分。')
    with open(os.path.join(OUTDIR, 'a2_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    log(f'C4-A2 DONE elapsed={time.time() - t0:.1f}s', LOGP)
    if not all_ok:
        sys.exit(2)


if __name__ == '__main__':
    main()
