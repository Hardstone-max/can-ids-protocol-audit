# -*- coding: utf-8 -*-
"""生成证据索引（含 SHA256），供 GPT/作者核对，不依赖本机路径之外的东西。"""
import hashlib, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from common_lean import outpath

ITEMS = [
    ('回单（主文件）', 'docs/回单_给GPT_20261109.md'),
    ('替换用新表', 'docs/新表_替换用_20261109.md'),
    ('硬件日清单', 'docs/硬件日清单_20261109.md'),
    ('进度日志', 'logs/PROGRESS.md'),
    ('A0 级联复现', 'out/a0/cascade_repro.json'),
    ('A0 Table III 存档核对', 'out/a0/table3_archive_check.json'),
    ('A1 混合流级联', 'out/a1/a1_intact.json'),
    ('A1 汇总表', 'out/a1/a1_summary.csv'),
    ('A2 PTQ', 'out/a2/a2_ptq.json'),
    ('A3 matched baselines', 'out/a3/a3_baselines.json'),
    ('A4 迁移', 'out/a4/a4_transfer.json'),
    ('A4 汇总表', 'out/a4/a4_table.csv'),
    ('A4 legacy 复现', 'out/a4/cd2_legacy_repro.txt'),
    ('A6 资源账本', 'out/a6/a6_resources.json'),
    ('A8 严格非空（归档脚本输出）', 'out/a8/a8_verify_output.txt'),
    ('Table VII 复现', 'out/a5/v7_legacy_repro.txt'),
    ('B0 规则族扫描', 'out/b0/b0_rules.json'),
    ('B0b 偏差阈值扫描', 'out/b0/b0b_dev.json'),
    ('B1 长跑', 'out/b1/b1_full_v2.json'),
    ('B1 全部回放汇总', 'out/b1/b1_summary.csv'),
    ('B1 告警分布', 'out/b1/b1_alarm_profile.json'),
    ('B1 ID 漂移', 'out/b1/b1_drift.json'),
    ('B1 dev 固件构建', 'out/b1/b1_build.json'),
    ('B1 min/max 固件构建', 'out/b1/b1_build_minmax.json'),
    ('B2 选段', 'out/b2/b2_windows.json'),
    ('B3 负对照', 'out/b3/b3_result.json'),
    ('B3 扰动固件', 'out/b3/b3_build.json'),
    ('C2 McNemar 表', 'out/c2_mcnemar/mcnemar.md'),    ('C2 McNemar 逐桶预测', 'out/c2_mcnemar/paired_predictions.npz'),    ('C2 双旋钮网格', 'out/c2_knobs/knobs.csv'),    ('C2 红队综合', 'out/c2_redteam/synthesis.md'),    ('交接包核验', 'data/a0_package_verify.json'),
    ('证据冻结清单', 'data/manifest_a0.json'),
]


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


rows = []
for role, rel in ITEMS:
    p = os.path.join(ROOT, rel.replace('/', os.sep))
    if not os.path.exists(p):
        rows.append((role, rel, 'MISSING', '', ''))
        continue
    rows.append((role, rel, os.path.getsize(p), sha(p)[:16], sha(p)))

lines = ['# 证据索引（2026-11-11）', '',
         '> 路径相对 `v5_supp_20261109/`。SHA256 取前 16 位用于核对；完整值见括号。', '',
         '| 内容 | 文件 | 字节 | SHA256(16) |', '|---|---|---:|---|']
for role, rel, size, h16, h in rows:
    lines.append(f'| {role} | `{rel}` | {size} | `{h16}` |')
lines += ['', '## 复现入口', '',
          '```powershell',
          "$py = 'E:\\SCI\\miniconda3\\envs\\canids\\python.exe'",
          '& $py v5_supp_20261109\\code\\a0_repro.py        # 级联复现 + CNN 存档分数',
          '& $py v5_supp_20261109\\code\\a1_intact.py       # 混合流级联',
          '& $py v5_supp_20261109\\code\\a2_ptq.py          # PTQ 层对齐',
          '& $py v5_supp_20261109\\code\\a3_baselines.py    # matched baselines',
          '& $py v5_supp_20261109\\code\\a4_transfer.py     # 迁移',
          '& $py v5_supp_20261109\\code\\a6_resources.py    # 资源账本',
          '& $py v5_supp_20261109\\code\\legacy\\verify_queue_1015_local_n1.py  # 严格非空',
          '```', '',
          '硬件脚本：`b1_build.py`（dev 固件）、`b1_build_minmax.py`（对照）、`b1_replay.py`（回放）、`b3_build.py`/`b3_run.py`（负对照）。']
out = os.path.join(ROOT, 'docs', '证据索引_20261109.md')
open(out, 'w', encoding='utf-8').write('\n'.join(lines) + '\n')
print('\n'.join(lines[:12]))
print('saved', out)
