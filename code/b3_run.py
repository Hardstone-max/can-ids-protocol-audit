# -*- coding: utf-8 -*-
"""B3：负对照——同一流、两板不同画像，逐帧 verdict 必须出现分歧

- F407：原 min/max 画像（firmware_can_minmax.elf）
- F103：扰动画像（ID 0x2A0 的 d0 max 96→32）
- 流：normal 留出段前 1,500 帧，500 fps 匀速（两板 ring 均 2048 槽）
"""
import os, sys, time, json, struct
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log
import can

LOGP = outpath('out', 'b3', 'b3_run.log')
os.environ['PYOCD_PACKS_PATH'] = r'E:\SCI\deployment\packs'
from pyocd.core.helpers import ConnectHelper

F103_UID = '0001A0000001'
F407_UID = '56004800120000433148534E'
F103_LOG_N, F103_LOG = 0x20000000, 0x20000010
F407_LOG_N, F407_LOG = 0x20000018, 0x20000024


def read_ring(t, addr_n, addr_log):
    n = min(int(t.read32(addr_n)), 2048)
    raw = t.read_memory_block8(addr_log, n * 20)
    out = []
    for i in range(n):
        ch = bytes(raw[i * 20:(i + 1) * 20])
        t_us, fid, dlc, a, hit, data = struct.unpack('<I H B B B 8s 3x', ch)
        out.append(dict(seq=i, t_us=t_us, id=fid, dlc=dlc, anom=a, data=list(data)))
    return out


def main():
    d = read_can(os.path.join(CH, 'normal.parquet')).sort_values('ts').reset_index(drop=True)
    cut = float(d.ts.quantile(0.70))
    seg = d[d.ts > cut].head(1500)
    V = seg[F8].values.astype('uint8'); ids = seg.id.values.astype(int)

    log('B3 连接 F103（attach）…', LOGP)
    s103 = ConnectHelper.session_with_chosen_probe(unique_id=F103_UID, target_override='stm32f103ze',
                                                   options={'connect_mode': 'attach'})
    s103.open(); t103 = s103.target
    t103.resume(); time.sleep(0.5)
    n0 = int(t103.read32(F103_LOG_N))
    log(f'  F103 基线 g_log_n={n0}', LOGP)

    log(f'  回放 {len(seg)} 帧 @500fps（含 0x2A0 帧 {int((ids==0x2A0).sum())} 个）', LOGP)
    bus = can.interface.Bus(interface='pcan', channel='PCAN_USBBUS1', bitrate=500000)
    wall0 = time.perf_counter()
    for i in range(len(seg)):
        target = i * 0.002
        while time.perf_counter() - wall0 < target:
            pass
        bus.send(can.Message(arbitration_id=int(ids[i]), data=bytes(V[i]), is_extended_id=False))
    bus.shutdown()
    time.sleep(1.0)

    t103.halt()
    ring103 = read_ring(t103, F103_LOG_N, F103_LOG)
    rx103 = int(t103.read32(F103_LOG_N + 4)); an103 = int(t103.read32(F103_LOG_N + 8))
    ovf103 = int(t103.read32(F103_LOG_N + 12))
    t103.resume(); s103.close()
    log(f'  F103 ring={len(ring103)} rx={rx103} anom={an103} ovf={ovf103}', LOGP)

    time.sleep(0.3)
    s407 = ConnectHelper.session_with_chosen_probe(unique_id=F407_UID, options={'connect_mode': 'attach'})
    s407.open(); t407 = s407.target
    t407.halt()
    ring407 = read_ring(t407, F407_LOG_N, F407_LOG)
    rx407 = int(t407.read32(0x20000008)); an407 = int(t407.read32(0x20000014))
    ovf407 = int(t407.read32(0x2000001C))
    t407.resume(); s407.close()
    log(f'  F407 ring={len(ring407)} rx={rx407} anom={an407} ovf={ovf407}', LOGP)

    n = min(len(ring103), len(ring407))
    mism = [i for i in range(n) if ring103[i]['anom'] != ring407[i]['anom'] or ring103[i]['id'] != ring407[i]['id']]
    mism_anom = [i for i in range(n) if ring103[i]['anom'] != ring407[i]['anom']]
    id_mism = sum(1 for i in range(n) if ring103[i]['id'] != ring407[i]['id'])
    log(f'  对比 {n} 帧：ID 不一致={id_mism}，verdict 不一致={len(mism_anom)} '
        f'（{len(mism_anom)/max(n,1)*100:.2f}%）', LOGP)
    ids_mism = [(ring407[i]['id'], ring407[i]['anom'], ring103[i]['anom']) for i in mism_anom[:10]]
    log(f'  样本（id, F407anom, F103anom）: {ids_mism}', LOGP)
    jdump(dict(n_compared=n, id_mismatch=id_mism, verdict_mismatch=len(mism_anom),
               mismatch_rate=round(len(mism_anom) / max(n, 1), 5),
               f103=dict(ring=len(ring103), rx=rx103, anom=an103, ovf=ovf103),
               f407=dict(ring=len(ring407), rx=rx407, anom=an407, ovf=ovf407),
               mismatch_samples=[dict(id=hex(ring407[i]['id']), f407=int(ring407[i]['anom']),
                                      f103=int(ring103[i]['anom'])) for i in mism_anom[:20]]),
          outpath('out', 'b3', 'b3_result.json'))
    log('B3-DONE', LOGP)


if __name__ == '__main__':
    main()
