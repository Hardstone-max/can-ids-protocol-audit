# -*- coding: utf-8 -*-
"""A0.1 证据冻结：对本文用到的数据、固件、日志、成稿与脚本做 SHA256 清单。
只读，不修改任何源文件。输出 v5_supp_20261109/data/manifest_a0.json
"""
import hashlib, json, os, sys, datetime
sys.stdout.reconfigure(encoding="utf-8")

ROOT = r'D:\AutoClaw\CAN入侵检测SCI论文\科研工作记录\第一篇SCI论文投稿前大修和润色_20261107'
V5 = os.path.join(ROOT, 'v5_supp_20261109')
OUT = os.path.join(V5, 'data', 'manifest_a0.json')

def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

groups = {
    'dataset_ch': [rf'E:\SCI\CAN_IDS\datasets\car_hacking_parquet\{n}.parquet'
                   for n in ['normal', 'dos', 'fuzzy', 'gear_spoof', 'rpm_spoof']],
    'dataset_otids': [rf'E:\SCI\CAN_IDS\datasets\otids_parquet\{n}.parquet'
                      for n in ['attack_free', 'dos', 'fuzzy', 'impersonation']],
    'dataset_road': sorted(__import__('glob').glob(r'E:\SCI\CAN_IDS\datasets\road_parquet\*.parquet')),
    'firmware_elf': [r'E:\SCI\deployment\mcu\firmware_can.elf', r'E:\SCI\deployment\mcu\firmware_can_logged.elf',
                     r'E:\SCI\deployment\f103\build\f103_detect.elf'],
    'firmware_map': [r'E:\SCI\deployment\mcu\firmware_can.map', r'E:\SCI\deployment\mcu\firmware_can_logged.map',
                     r'E:\SCI\deployment\f103\build\f103_detect.map'],
    'run_json': [r'E:\SCI\CAN_IDS\runs\paper1_replay_logged_20261105.json',
                 r'E:\SCI\CAN_IDS\runs\paper1_replay_f103_20261105.json'],
    'legacy_out': [r'E:\SCI\CAN_IDS\workspace\two_stage_v2_output_fixed.txt',
                   r'E:\SCI\CAN_IDS\workspace\cnn_v4_multiseed_results.json'],
    'v4_delivery': [os.path.join(ROOT, 'GPT61sol_20261108', 'outputs', n) for n in
                    ['manuscript_v4_IEEE_SensorsJournal_双栏_作者确认稿.docx',
                     'manuscript_v4_IEEE_SensorsJournal_双栏_作者确认稿.pdf',
                     'manuscript_v4_正文与公式.md']],
    'legacy_code': [rf'E:\SCI\CAN_IDS\workspace\{n}.py' for n in
                    ['prior_features', 'two_stage_v1', 'two_stage_v2', 'sensitivity_v1', 'rf_baseline_v9',
                     'cnn_v3', 'cnn_v4', 'cnn_v4_multiseed', 'cross_dataset_v1', 'cross_dataset_v2',
                     'matrix3_v1', 'hoto_experiment', 'v7_masquerade', 'road_dense_v2', 'road_select',
                     'gen_byte_rules', 'patch_rules', 'final_replay', 'final_replay_logged',
                     'final_replay_f103', 'final_replay_f103_v2', 'ood_v2', 'ood_v3']],
    'firmware_src': [r'E:\SCI\deployment\mcu\main_can.c', r'E:\SCI\deployment\mcu\main_can_logged.c',
                     r'E:\SCI\deployment\mcu\byte_rules.h', r'E:\SCI\CAN_IDS\deployment_mcu\main_can_f103.c'],
}

out = {'generated_at': datetime.datetime.now().isoformat(timespec='seconds'),
       'root': ROOT, 'groups': {}}
n_ok = n_miss = 0
for g, paths in groups.items():
    rows = []
    for p in paths:
        if not os.path.exists(p):
            rows.append({'path': p, 'status': 'MISSING'}); n_miss += 1; continue
        st = os.stat(p)
        rows.append({'path': p, 'size': st.st_size,
                     'mtime': datetime.datetime.fromtimestamp(st.st_mtime).isoformat(timespec='seconds'),
                     'sha256': sha256(p), 'status': 'ok'})
        n_ok += 1
    out['groups'][g] = rows
    print(f'{g:16s} {len(rows):3d} files  ' + ', '.join(f'{os.path.basename(r["path"])}:{r["status"]}' for r in rows[:3]) + ' ...')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, 'w', encoding='utf-8') as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print(f'\nok={n_ok} missing={n_miss} -> {OUT}')
