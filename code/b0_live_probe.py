# -*- coding: utf-8 -*-
"""B0.2 现场探针：总线是否静默、两个 CH340 各是谁、板上固件在打印什么。只读，不烧录。"""
import sys, os, time, json
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath, jdump
import can, serial

res = {'t': time.strftime('%Y-%m-%d %H:%M:%S')}

# 1) 总线静默检查
try:
    bus = can.interface.Bus(interface='pcan', channel='PCAN_USBBUS1', bitrate=500000)
    frames = []
    t0 = time.time()
    while time.time() - t0 < 3.0:
        m = bus.recv(timeout=0.2)
        if m is not None:
            frames.append({'id': hex(m.arbitration_id), 'dlc': m.dlc, 't': round(time.time() - t0, 3)})
            if len(frames) >= 50:
                break
    bus.shutdown()
    res['bus'] = {'frames': len(frames), 'sample': frames[:10]}
    print(f"总线 3 s 收到 {len(frames)} 帧", frames[:3])
except Exception as e:
    res['bus'] = {'error': repr(e)}
    print('总线检测失败', repr(e))

# 2) 两个 CH340 各打印什么
for port in ['COM5', 'COM7']:
    try:
        s = serial.Serial(port, 115200, timeout=0.2)
        time.sleep(0.3)
        s.reset_input_buffer()
        buf = b''
        t0 = time.time()
        while time.time() - t0 < 2.2:
            buf += s.read(4096)
            time.sleep(0.05)
        s.close()
        txt = buf.decode('ascii', errors='replace')
        lines = [l for l in txt.splitlines() if l.strip()]
        res[port] = {'bytes': len(buf), 'lines': lines[:8]}
        print(f'--- {port}: {len(buf)} B')
        for l in lines[:8]:
            print('   ', l[:120])
    except Exception as e:
        res[port] = {'error': repr(e)}
        print(f'{port} 打开失败', repr(e))

jdump(res, outpath('out', 'b0', 'b0_live.json'))
