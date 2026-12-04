# -*- coding: utf-8 -*-
"""B1b：构建"原 min/max 规则 + 去掉逐帧 UART 打印"的对照固件（用于板上复现高误报）。

与 b1_build.py 的唯一差别：画像用原始 byte_rules.h，规则块不改，只去掉每 50 帧的 UART 打印。
"""
import os, sys, json, subprocess, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath, jdump, log

LOGP = outpath('out', 'b1', 'b1_build_minmax.log')
SRC = r'E:\SCI\deployment\mcu\main_can_logged.c'
HDR = r'E:\SCI\deployment\mcu\byte_rules.h'
STARTUP = r'E:\SCI\deployment\mcu\startup_stm32f407.s'
LD = r'E:\SCI\deployment\mcu\STM32F407VG.ld'
GCC = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-gcc.exe'
SIZE = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-size.exe'
BUILD = outpath('out', 'b1', 'build_minmax')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def main():
    os.makedirs(BUILD, exist_ok=True)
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
    cp = os.path.join(BUILD, 'main_can_minmax.c')
    open(cp, 'w', encoding='utf-8', newline='\n').write(src)
    hp = os.path.join(BUILD, 'byte_rules.h')
    open(hp, 'wb').write(open(HDR, 'rb').read())
    elf = os.path.join(BUILD, 'firmware_can_minmax.elf')
    mp = os.path.join(BUILD, 'firmware_can_minmax.map')
    cmd = [GCC, '-mcpu=cortex-m4', '-mthumb', '-mfloat-abi=hard', '-mfpu=fpv4-sp-d16', '-O2', '-ffreestanding',
           '-I', BUILD, cp, STARTUP, '-T', LD, '-nostdlib', '-lgcc',
           '-Wl,--no-warn-rwx-segments,-Map=' + mp, '-o', elf]
    with open(os.path.join(BUILD, 'build.log'), 'w') as bf:
        r = subprocess.run(cmd, stdout=bf, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log('BUILD FAILED: ' + open(os.path.join(BUILD, 'build.log'), encoding='utf-8', errors='replace').read()[-800:], LOGP)
        return
    with open(os.path.join(BUILD, 'size.log'), 'w') as sf:
        subprocess.run([SIZE, elf], stdout=sf, stderr=subprocess.STDOUT)
    sz = open(os.path.join(BUILD, 'size.log'), encoding='utf-8', errors='replace').read().strip()
    log('  ' + sz, LOGP)
    jdump(dict(ok=True, elf=elf, size_line=sz, elf_sha256=sha(elf)), outpath('out', 'b1', 'b1_build_minmax.json'))
    log('B1B-BUILD-DONE', LOGP)


if __name__ == '__main__':
    main()
