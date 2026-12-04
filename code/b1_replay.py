# -*- coding: utf-8 -*-
"""B 组通用回放器：按原始时间戳（或固定节拍）把 CH 数据注入 500 kbps 总线，
同时读 F407 的 UART STATS，给出发送/板收/告警的增量。

用法示例
  python b1_replay.py --dataset normal --start 0.70 --dur 10 --rate true --port COM5 --tag pilot
  python b1_replay.py --dataset dos --start 0.40 --dur 120 --rate true --filter attack --tag mixed
"""
import os, sys, json, time, argparse, threading
sys.stdout.reconfigure(encoding='utf-8')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common_lean import CH, F8, outpath, read_can, jdump, log
import can, serial

LOGP = outpath('out', 'b1', 'replay.log')
p = argparse.ArgumentParser()
p.add_argument('--dataset', default='normal')
p.add_argument('--start', type=float, default=0.0, help='时间起点（文件时长的比例）')
p.add_argument('--dur', type=float, default=10.0, help='回放时长（秒，原始时间）')
p.add_argument('--rate', default='true', choices=['true', 'fixed'])
p.add_argument('--fps', type=float, default=500.0, help='fixed 模式帧率')
p.add_argument('--filter', default='none', choices=['none', 'attack', 'benign'])
p.add_argument('--port', default='COM5')
p.add_argument('--pace', type=float, default=0.0, help='fixed 模式每帧间隔（秒），>0 时覆盖 fps')
p.add_argument('--tag', default='run')
args = p.parse_args()


class Uart(threading.Thread):
    def __init__(self, port):
        super().__init__(daemon=True)
        self.s = serial.Serial(port, 115200, timeout=0.05)
        self.s.reset_input_buffer()
        self.lines = []
        self.stop = False

    def run(self):
        buf = b''
        while not self.stop:
            try:
                buf += self.s.read(4096)
            except Exception:
                break
            while b'\n' in buf:
                ln, buf = buf.split(b'\n', 1)
                t = ln.decode('ascii', errors='replace').strip()
                if t:
                    self.lines.append((time.time(), t))

    def last_stats(self, within=3.0):
        now = time.time()
        rx = an = None
        for t, ln in reversed(self.lines):
            if now - t > within:
                break
            if 'STATS' in ln:
                try:
                    rx = int(ln.split('rx=')[1].split()[0])
                    an = int(ln.split('anom=')[1].split()[0])
                except Exception:
                    pass
                if rx is not None:
                    return rx, an
        return rx, an


def main():
    log(f'回放 {args.dataset} start={args.start} dur={args.dur} rate={args.rate} filter={args.filter}', LOGP)
    d = read_can(os.path.join(CH, args.dataset + '.parquet'))
    d = d.sort_values('ts', kind='mergesort').reset_index(drop=True)
    t0 = float(d.ts.iloc[0]); d['ts'] -= t0
    span = float(d.ts.iloc[-1])
    a, b = args.start * span, args.start * span + args.dur
    seg = d[(d.ts >= a) & (d.ts < b)].copy()
    if args.filter == 'attack':
        seg = seg[seg.label == 1]
    elif args.filter == 'benign':
        seg = seg[seg.label == 0]
    seg = seg.reset_index(drop=True)
    if len(seg) == 0:
        log('  空段，退出', LOGP); return
    seg['ts'] -= seg.ts.iloc[0]
    nat_fps = len(seg) / max(float(seg.ts.iloc[-1]), 1e-9)

    u = Uart(args.port); u.start(); time.sleep(1.6)
    rx0, an0 = u.last_stats(2.0)
    log(f'  基线 rx={rx0} anom={an0}；段内帧={len(seg)} 原始速率={nat_fps:.1f}/s', LOGP)

    bus = can.interface.Bus(interface='pcan', channel='PCAN_USBBUS1', bitrate=500000)
    V = seg[F8].values.astype('uint8')
    ids = seg.id.values.astype(int)
    ts = seg.ts.values
    wall0 = time.perf_counter()
    late = 0
    for i in range(len(seg)):
        if args.rate == 'true':
            target = ts[i]
        else:
            target = i * (args.pace if args.pace > 0 else 1.0 / args.fps)
        now = time.perf_counter() - wall0
        if target > now:
            dt = target - now
            if dt > 0.0015:
                time.sleep(dt - 0.001)
            while time.perf_counter() - wall0 < target:
                pass
        elif now - target > 0.005:
            late += 1
        bus.send(can.Message(arbitration_id=int(ids[i]), data=bytes(V[i]), is_extended_id=False))
    wall = time.perf_counter() - wall0
    bus.shutdown()
    time.sleep(2.0)
    rx1, an1 = u.last_stats(3.0)
    time.sleep(0.2); u.stop = True
    drx = (rx1 - rx0) if (rx1 is not None and rx0 is not None) else None
    dan = (an1 - an0) if (an1 is not None and an0 is not None) else None

    out = dict(tag=args.tag, dataset=args.dataset, start=args.start, dur=args.dur, rate=args.rate,
               filter=args.filter, frames=int(len(seg)), native_fps=round(nat_fps, 1),
               wall_s=round(wall, 3), achieved_fps=round(len(seg) / max(wall, 1e-9), 1),
               late_frames=int(late), rx0=rx0, anom0=an0, rx1=rx1, anom1=an1,
               rx_delta=drx, anom_delta=dan,
               loss=(None if drx is None else int(len(seg) - drx)),
               fpr=(None if not drx or dan is None else round(dan / drx, 5)))
    log(f'  发送={len(seg)} 实际={out["achieved_fps"]}/s 迟到={late} 板收增量={drx} 告警增量={dan} '
        f'丢失={out["loss"]} 告警率={out["fpr"]}', LOGP)
    jdump(out, outpath('out', 'b1', f'b1_{args.tag}.json'))
    # 附：每秒 STATS 序列
    rows = [(round(t - u.lines[0][0], 2), ln) for t, ln in u.lines if 'STATS' in ln]
    with open(outpath('out', 'b1', f'b1_{args.tag}_stats.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(f'{t}\t{ln}' for t, ln in rows))


if __name__ == '__main__':
    main()
