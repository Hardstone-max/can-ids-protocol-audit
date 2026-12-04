# -*- coding: utf-8 -*-
"""B1c：与 dev 规则同画像（normal 前 70%）的 min/max 固件——单因素消融用。

与 b1_build.py 的唯一差别：规则是 per-ID per-byte [min,max]；画像训练段同样是前 70%。
这样 min/max vs deviation 只差"规则族"，不再混入画像训练段的差异。
"""
import os, sys, json, subprocess, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log

LOGP = outpath('out', 'b1', 'b1_build_minmax70.log')
SRC = r'E:\SCI\deployment\mcu\main_can_logged.c'
STARTUP = r'E:\SCI\deployment\mcu\startup_stm32f407.s'
LD = r'E:\SCI\deployment\mcu\STM32F407VG.ld'
GCC = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-gcc.exe'
SIZE = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-size.exe'
BUILD = outpath('out', 'b1', 'build_minmax70')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    os.makedirs(BUILD, exist_ok=True)
    nrm = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    cut = float(nrm.ts.quantile(0.70))
    ptr = nrm[nrm.ts <= cut]
    prof = {}
    for gid, sub in ptr.groupby('id'):
        V = sub[F8].values.astype(np.int32)
        prof[int(gid)] = (V.min(0), V.max(0), len(sub))
    log(f'  画像(前70%): ID={len(prof)} 训练帧={len(ptr):,}', LOGP)

    hdr = ['/* min/max profile built from CH normal first 70pct (by time): single-factor control */',
           '#pragma once', '#include <stdint.h>',
           'typedef struct { uint16_t id; uint8_t minv[8]; uint8_t maxv[8]; } byte_rule_t;',
           'static const byte_rule_t BYTE_RULES[] = {']
    for gid in sorted(prof):
        mn, mx, n = prof[gid]
        hdr.append('  {0x%03X,{%s},{%s}},' % (gid, ','.join(str(int(x)) for x in mn), ','.join(str(int(x)) for x in mx)))
    hdr += ['};', '#define BYTE_RULES_N (sizeof(BYTE_RULES)/sizeof(BYTE_RULES[0]))', '']
    hp = os.path.join(BUILD, 'byte_rules.h')
    open(hp, 'w', encoding='ascii').write('\n'.join(hdr))

    src = open(SRC, encoding='utf-8', errors='replace').read().replace('\r\n', '\n')
    dbg = '''            if (g_rx_total % 50 == 0) {
            uart_puts("F"); uart_putdec(g_rx_total);
            uart_puts(" id=0x"); uart_puthex(id);
            uart_puts(" dlc="); uart_putdec(dlc);
            uart_puts(" a="); uart_putdec(anom);
            uart_puts(" raw="); uart_puthex(rir); uart_puts(","); uart_puthex(rdt);
            uart_puts(","); uart_puthex(d0); uart_puts(","); uart_puthex(d1);
            }'''
    assert dbg in src
    src = src.replace(dbg, '            /* per-frame UART report removed */', 1)
    cp = os.path.join(BUILD, 'main_can_minmax70.c')
    open(cp, 'w', encoding='utf-8', newline='\n').write(src)

    elf = os.path.join(BUILD, 'firmware_can_minmax70.elf')
    mp = os.path.join(BUILD, 'firmware_can_minmax70.map')
    cmd = [GCC, '-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=hard', '-mfpu=fpv4-sp-d16', '-O2', '-ffreestanding',
           '-I', BUILD, cp, STARTUP, '-T', LD, '-nostdlib', '-lgcc',
           '-Wl,--no-warn-rwx-segments,-Map=' + mp, '-o', elf]
    with open(os.path.join(BUILD, 'build.log'), 'w') as bf:
        r = subprocess.run(cmd, stdout=bf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log('BUILD FAILED', LOGP)
        jdump(dict(ok=False), outpath('out', 'b1', 'b1_build_minmax70.json'))
        return
    with open(os.path.join(BUILD, 'size.log'), 'w') as sf:
        subprocess.run([SIZE, elf], stdout=sf, stderr=subprocess.STDOUT)
    sz = open(os.path.join(BUILD, 'size.log'), encoding='utf-8', errors='replace').read().strip()
    log('  ' + sz, LOGP)
    jdump(dict(ok=True, elf=elf, size_line=sz, split_time_s=cut, train_frames=int(len(ptr)),
               elf_sha256=sha(elf), header_sha256=sha(hp)), outpath('out', 'b1', 'b1_build_minmax70.json'))
    log('B1C-BUILD-DONE', LOGP)


if __name__ == '__main__':
    main()
