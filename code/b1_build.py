# -*- coding: utf-8 -*-
"""B1 预处理：生成"偏差规则"画像头 + 固件源 + 离线编译（不需要板卡）

规则：未知 ID → 异常；已知 ID → sum_b |x_b - mu_b| > SUM_TH 判异常
其中 mu 由 normal 前 70%（按时间）逐 ID 学习，SUM_TH = 8 × 良性 q99.9（与 B0b 的 dev 规则一致）

同时修掉现固件的一个潜在 bug：规则比较用的是 XOR 过的 id_t/d0_t/d1_t，
当 DWT 计数 t0 的第 31 位为 1（约 268 s 后）会翻转最低位，导致白名单误判。
本版本用未 XOR 的原始值做规则判定，XOR 只保留给计时/日志。
"""
import os, sys, json, subprocess, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log

LOGP = outpath('out', 'b1', 'b1_build.log')
SRC = r'E:\SCI\deployment\mcu\main_can_logged.c'
STARTUP = r'E:\SCI\deployment\mcu\startup_stm32f407.s'
LD = r'E:\SCI\deployment\mcu\STM32F407VG.ld'
GCC = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-gcc.exe'
SIZE = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-size.exe'
BUILD = outpath('out', 'b1', 'build')


def main():
    os.makedirs(BUILD, exist_ok=True)
    log('B1 预处理：偏差规则固件', LOGP)
    nrm = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    cut = float(nrm.ts.quantile(0.70))
    ptr = nrm[nrm.ts <= cut]
    prof, devs = {}, []
    for gid, sub in ptr.groupby('id'):
        V = sub[F8].values.astype(np.float32)
        mu = V.mean(0)
        prof[int(gid)] = np.clip(np.rint(mu), 0, 255).astype(int)
        devs.append(np.abs(V - mu).mean(1))
    th = float(np.quantile(np.concatenate(devs), 0.999))
    sum_th = int(np.floor(8 * th))
    log(f'  画像 ID={len(prof)} q99.9(dev)={th:.3f} SUM_TH={sum_th}', LOGP)

    hdr = ['/* deviation-rule profile built from CH normal first 70% (by time) */',
           '/* rule: unknown ID -> anomaly; else sum_b |x_b - mu_b| > DEV_SUM_THRESHOLD */',
           '#pragma once', '#include <stdint.h>',
           'typedef struct { uint16_t id; uint8_t mu[8]; } dev_rule_t;',
           'static const dev_rule_t DEV_RULES[] = {']
    for gid in sorted(prof):
        hdr.append('  {0x%03X,{%s}},' % (gid, ','.join(str(int(x)) for x in prof[gid])))
    hdr += ['};', '#define DEV_RULES_N (sizeof(DEV_RULES)/sizeof(DEV_RULES[0]))',
            '#define DEV_SUM_THRESHOLD %d' % sum_th, '']
    hp = os.path.join(BUILD, 'byte_rules_dev.h')
    open(hp, 'w', encoding='ascii').write('\n'.join(hdr))

    src = open(SRC, encoding='utf-8', errors='replace').read().replace('\r\n', '\n')
    assert '#include "byte_rules.h"' in src
    src = src.replace('#include "byte_rules.h"', '#include "byte_rules_dev.h"', 1)

    old = '''            uint32_t anom = 0;
            uint32_t hit = BYTE_RULES_N;
            for (uint32_t i = 0; i < BYTE_RULES_N; i++) {
                if (BYTE_RULES[i].id == (uint16_t)id_t) { hit = i; break; }
            }
            if (hit == BYTE_RULES_N) {
                anom = 1;   /* 未知 ID: 白名单外 */
            } else {
                const uint8_t *pb = (const uint8_t *)&d0_t, *qb = (const uint8_t *)&d1_t;
                uint8_t bx[8] = {pb[0], pb[1], pb[2], pb[3], qb[0], qb[1], qb[2], qb[3]};
                for (int i = 0; i < 8; i++) {
                    if (bx[i] < BYTE_RULES[hit].minv[i] || bx[i] > BYTE_RULES[hit].maxv[i]) { anom = 1; break; }
                }
            }'''
    new = '''            uint32_t anom = 0;
            uint32_t hit = DEV_RULES_N;
            for (uint32_t i = 0; i < DEV_RULES_N; i++) {
                if (DEV_RULES[i].id == (uint16_t)id) { hit = i; break; }
            }
            if (hit == DEV_RULES_N) {
                anom = 1;   /* unknown ID */
            } else {
                const uint8_t *pb = (const uint8_t *)&d0, *qb = (const uint8_t *)&d1;
                uint8_t bx[8] = {pb[0], pb[1], pb[2], pb[3], qb[0], qb[1], qb[2], qb[3]};
                uint32_t s = 0;
                for (int i = 0; i < 8; i++) {
                    int d = (int)bx[i] - (int)DEV_RULES[hit].mu[i];
                    s += (uint32_t)(d < 0 ? -d : d);
                }
                if (s > DEV_SUM_THRESHOLD) anom = 1;
            }'''
    assert old in src, 'rule block not found'
    src = src.replace(old, new, 1)
    src = src.replace('BYTE_RULES_N ? 0xFFu : hit', 'DEV_RULES_N ? 0xFFu : hit')
    dbg_old = '''            if (g_rx_total % 50 == 0) {
            uart_puts("F"); uart_putdec(g_rx_total);
            uart_puts(" id=0x"); uart_puthex(id);
            uart_puts(" dlc="); uart_putdec(dlc);
            uart_puts(" a="); uart_putdec(anom);
            uart_puts(" raw="); uart_puthex(rir); uart_puts(","); uart_puthex(rdt);
            uart_puts(","); uart_puthex(d0); uart_puts(","); uart_puthex(d1);
            }'''
    dbg_new = '''            /* per-frame UART report removed: it blocked ~5 ms per 50 frames */'''
    if dbg_old in src:
        src = src.replace(dbg_old, dbg_new, 1)
        log('  已移除每 50 帧一次的 UART 打印', LOGP)
    cp = os.path.join(BUILD, 'main_can_dev.c')
    open(cp, 'w', encoding='utf-8', newline='\n').write(src)

    elf = os.path.join(BUILD, 'firmware_can_dev.elf')
    mp = os.path.join(BUILD, 'firmware_can_dev.map')
    cmd = [GCC, '-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=hard', '-mfpu=fpv4-sp-d16', '-O2', '-ffreestanding',
           '-I', BUILD, cp, STARTUP, '-T', LD, '-nostdlib', '-lgcc',
           '-Wl,--no-warn-rwx-segments,-Map=' + mp, '-o', elf]
    log('  编译中…', LOGP)
    blog = os.path.join(BUILD, 'build.log')
    with open(blog, 'w') as bf:
        r = subprocess.run(cmd, stdout=bf, stderr=subprocess.STDOUT)
    txt = open(blog, encoding='utf-8', errors='replace').read()
    if r.returncode != 0:
        log('  BUILD FAILED: ' + txt[-800:], LOGP)
        jdump(dict(ok=False, log=txt[-3000:]), outpath('out', 'b1', 'b1_build.json'))
        return
    slog = os.path.join(BUILD, 'size.log')
    with open(slog, 'w') as sf:
        subprocess.run([SIZE, elf], stdout=sf, stderr=subprocess.STDOUT)
    sz = open(slog, encoding='utf-8', errors='replace').read().strip()
    log('  ' + sz, LOGP)
    import hashlib
    def sha(p):
        return hashlib.sha256(open(p, 'rb').read()).hexdigest()
    jdump(dict(ok=True, profile_ids=len(prof), dev_q999=th, sum_threshold=sum_th,
               split_time_s=cut, train_frames=int(len(ptr)),
               header=dict(path=hp, sha256=sha(hp)),
               source=dict(path=cp, sha256=sha(cp)),
               elf=dict(path=elf, size=os.path.getsize(elf), sha256=sha(elf)),
               size_line=sz), outpath('out', 'b1', 'b1_build.json'))
    log('B1-BUILD-DONE', LOGP)


if __name__ == '__main__':
    main()
