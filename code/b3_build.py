# -*- coding: utf-8 -*-
"""B3 准备：给 F103 构建一份"被扰动的 min/max 画像"固件。

扰动：取 replay 流里出现较多的 ID 0x2A0，找出 8 字节中范围最大的一字节，
把它的 max 收紧到该字节在良性流中的中位数 → 约一半的 0x2A0 帧在 F103 上会判异常，
而 F407（原画像）不会。这样"逐帧 verdict 对比"若能发现差异，就证明该对比不是恒真。
"""
import os, sys, json, subprocess, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log

LOGP = outpath('out', 'b3', 'b3_build.log')
F103 = r'E:\SCI\deployment\f103'
GCC = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-gcc.exe'
SIZE = r'E:\SCI\deployment\arm-gcc\xpack-arm-none-eabi-gcc-15.2.1-1.1\bin\arm-none-eabi-size.exe'
BUILD = outpath('out', 'b3', 'build')


def main():
    os.makedirs(BUILD, exist_ok=True)
    nrm = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    tgt = 0x2A0
    sub = nrm[nrm.id == tgt]
    V = sub[F8].values.astype(np.int32)
    rng = V.max(0) - V.min(0)
    b = int(np.argmax(rng))
    med = int(np.median(V[:, b]))
    log(f'  ID 0x2A0 帧={len(sub)} 最宽字节=d{b} 范围=[{V[:,b].min()},{V[:,b].max()}] 中位={med}', LOGP)

    # 读原头文件，解析并扰动
    src = open(os.path.join(F103, 'byte_rules.h'), encoding='utf-8', errors='replace').read()
    lines = src.splitlines()
    out_lines = []
    changed = False
    for ln in lines:
        if ln.strip().startswith('{0x2A0,'):
            # 形如 {0x2A0,{...},{...}},
            import re
            m = re.match(r'^(\s*\{0x2A0,\{)([^}]*)(\},\{)([^}]*)(\}\},)\s*$', ln)
            assert m, ln
            mins = [int(x) for x in m.group(2).split(',')]
            maxs = [int(x) for x in m.group(4).split(',')]
            before = maxs[b]
            maxs[b] = min(maxs[b], med)
            out_lines.append(m.group(1) + ','.join(map(str, mins)) + m.group(3) + ','.join(map(str, maxs)) + m.group(5))
            changed = True
            log(f'  扰动: 0x2A0 maxv[{b}] {before} -> {maxs[b]}', LOGP)
        else:
            out_lines.append(ln)
    assert changed, '0x2A0 not found'
    hp = os.path.join(BUILD, 'byte_rules.h')
    open(hp, 'w', encoding='utf-8').write('\n'.join(out_lines) + '\n')

    # 复制源/启动/链接脚本
    import shutil
    for f, d in [(os.path.join(F103, 'src', 'main_can_f103.c'), 'main_can_f103.c'),
                 (os.path.join(F103, 'startup_stm32f103.s'), 'startup_stm32f103.s'),
                 (os.path.join(F103, 'STM32F103ZE.ld'), 'STM32F103ZE.ld')]:
        shutil.copy(f, os.path.join(BUILD, d))
    elf = os.path.join(BUILD, 'f103_perturbed.elf')
    mp = os.path.join(BUILD, 'f103_perturbed.map')
    cmd = [GCC, '-mcpu=cortex-m3', '-mthumb', '-O2', '-ffreestanding', '-Wall', '-Wextra', '-I', BUILD,
           os.path.join(BUILD, 'startup_stm32f103.s'), os.path.join(BUILD, 'main_can_f103.c'),
           '-T', os.path.join(BUILD, 'STM32F103ZE.ld'), '-nostdlib', '-lgcc',
           '-Wl,--gc-sections,-Map=' + mp, '-o', elf]
    with open(os.path.join(BUILD, 'build.log'), 'w') as bf:
        r = subprocess.run(cmd, stdout=bf, stderr=subprocess.STDOUT)
    txt = open(os.path.join(BUILD, 'build.log'), encoding='utf-8', errors='replace').read()
    if r.returncode != 0:
        log('BUILD FAILED: ' + txt[-800:], LOGP)
        jdump(dict(ok=False, log=txt[-3000:]), outpath('out', 'b3', 'b3_build.json'))
        return
    with open(os.path.join(BUILD, 'size.log'), 'w') as sf:
        subprocess.run([SIZE, elf], stdout=sf, stderr=subprocess.STDOUT)
    sz = open(os.path.join(BUILD, 'size.log'), encoding='utf-8', errors='replace').read().strip()
    log('  ' + sz, LOGP)
    jdump(dict(ok=True, target_id='0x2A0', byte=b, median=med, elf=elf, size_line=sz,
               elf_sha256=hashlib.sha256(open(elf, 'rb').read()).hexdigest(),
               header_sha256=hashlib.sha256(open(hp, 'rb').read()).hexdigest()),
          outpath('out', 'b3', 'b3_build.json'))
    log('B3-BUILD-DONE', LOGP)


if __name__ == '__main__':
    main()
