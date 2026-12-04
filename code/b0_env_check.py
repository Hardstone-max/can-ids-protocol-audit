# -*- coding: utf-8 -*-
"""B 组环境自检：PCAN / 串口 / 调试探针 / CAN 总线静默

按《CAN-IDS测试交接.md》§3 铁律先检查，不做任何烧录或注入。
"""
import os, sys, json, time
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import outpath, jdump

out = {}
# 1) 串口
import serial.tools.list_ports as lp
ports = []
for p in lp.comports():
    ports.append(dict(device=p.device, desc=p.description, hwid=p.hwid))
out['serial'] = ports
print('串口:', json.dumps(ports, ensure_ascii=False, indent=1))

# 2) PCAN
try:
    import can
    cfgs = can.detect_available_configs(interfaces=['pcan'])
    out['pcan_configs'] = cfgs
    print('PCAN configs:', cfgs)
except Exception as e:
    out['pcan_error'] = repr(e)
    print('PCAN 检测失败:', repr(e))

# 3) 调试探针
try:
    from pyocd.core.helpers import ConnectHelper
    probes = ConnectHelper.get_all_connected_probes(blocking=False)
    out['probes'] = [dict(uid=p.unique_id, name=p.product_name, info=p.description) for p in probes]
    print('探针:', json.dumps(out['probes'], ensure_ascii=False, indent=1))
except Exception as e:
    out['probe_error'] = repr(e)
    print('探针检测失败:', repr(e))

jdump(out, outpath('out', 'b0', 'b0_env.json'))
print('saved')
