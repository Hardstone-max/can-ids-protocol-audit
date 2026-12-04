# -*- coding: utf-8 -*-
"""A6：资源账本闭环（E7 / C14）

对象口径必须分开：
  header 文件长度 ≠ 数组 ROM ≠ 固件 text ≠ 运行时 bss/栈/环形缓冲
本脚本只读 ELF/MAP/头文件，不改任何构建产物。
"""
import hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common_lean import outpath, jdump

RAW = outpath('out', 'a6', 'size_raw.txt')
ELFS = [r'E:\SCI\deployment\mcu\firmware_can.elf',
        r'E:\SCI\deployment\mcu\firmware_can_logged.elf',
        r'E:\SCI\deployment\f103\build\f103_detect.elf']
MAPS = [r'E:\SCI\deployment\mcu\firmware_can.map',
        r'E:\SCI\deployment\mcu\firmware_can_logged.map',
        r'E:\SCI\deployment\f103\build\f103_detect.map']
HDR = r'E:\SCI\deployment\mcu\byte_rules.h'


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


txt = open(RAW, encoding='utf-8', errors='replace').read().lstrip('\ufeff')
rows = []
cur, secs, tot = None, {}, None
for ln in txt.splitlines():
    if ln.startswith('=== '):
        cur, secs, tot = ln[4:].strip(), {}, None
        continue
    m = re.match(r'^\.(\S+)\s+(\d+)\s+(\d+)', ln.strip())
    if m:
        secs[m.group(1)] = int(m.group(2))
        continue
    m = re.match(r'^\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\w+)\s+(.+\.elf)\s*$', ln)
    if m and cur and cur.endswith('.elf'):
        tot = dict(text=int(m.group(1)), data=int(m.group(2)), bss=int(m.group(3)))
        elf = os.path.basename(cur)
        mp = next((x for x in MAPS if os.path.basename(x).replace('.map', '') == elf.replace('.elf', '')), None)
        rows.append(dict(
            elf=elf, path=cur, size_total=tot,
            sections={k: v for k, v in secs.items() if k in ('isr_vector', 'text', 'data', 'bss', '_stack')},
            mtime=__import__('time').strftime('%Y-%m-%d %H:%M', __import__('time').localtime(os.path.getmtime(cur))),
            elf_sha256=sha(cur),
            map=os.path.basename(mp) if mp and os.path.exists(mp) else None,
            map_sha256=sha(mp) if mp and os.path.exists(mp) else None,
        ))

hdr_txt = open(HDR, encoding='utf-8', errors='replace').read()
n_rules = len(re.findall(r'^\s*\{0x[0-9A-Fa-f]+,\{', hdr_txt, flags=re.M))
rule_bytes = n_rules * 18   # uint16 id + 8 + 8
res = dict(
    generated=__import__('datetime').datetime.now().isoformat(timespec='seconds'),
    header=dict(path=HDR, file_bytes=os.path.getsize(HDR), sha256=sha(HDR), n_rules=n_rules,
                array_bytes_est=rule_bytes,
                note='file_bytes 是头文件文本长度（含注释/空白），不是 ROM 占用'),
    builds=rows,
    ring=dict(bytes_per_entry=20, slots=2048, bytes=20 * 2048,
              note='逐帧日志环形缓冲：g_log[2048]，每槽 20 B（t_us/ID/DLC/verdict/hit/8B data）'),
)

# 口径表
tab = []
for r in rows:
    s = r['sections']
    tab.append(dict(
        build=r['elf'], mtime=r['mtime'],
        flash_text=r['size_total']['text'],
        code_only=s.get('text'), vectors=s.get('isr_vector'),
        ram_static=r['size_total']['bss'], stack=s.get('_stack'),
        ring=2048 * 20 if 'f103_detect' in r['elf'] or 'logged' in r['elf'] else 0,
    ))
res['table'] = tab

jdump(res, outpath('out', 'a6', 'a6_resources.json'))
print(json.dumps(tab, ensure_ascii=False, indent=1))
print(f"\nbyte_rules.h: {os.path.getsize(HDR)} B 文本, {n_rules} 条规则, 数组约 {rule_bytes} B, sha={res['header']['sha256'][:16]}")
print('saved', outpath('out', 'a6', 'a6_resources.json'))
