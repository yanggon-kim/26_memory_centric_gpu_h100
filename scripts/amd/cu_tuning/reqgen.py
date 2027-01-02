"""P4.1: streaming-read bandwidth against the number of active CUs and bytes in flight per CU (useful bytes fixed, 4 GB buffer)."""
import argparse
import statistics as S

import torch

import common
import culib

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
a = p.parse_args()
w = common.Out(a.out)
full, cmap, tel = common.setup(w, a.out)
buf = torch.ones(1 << 30, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 22, dtype=torch.int32, device='cuda')
for n in common.COUNTS[full]:
    for alt in ((False, True) if n == full // 2 else (False,)):
        s = torch.cuda.ExternalStream(culib.raw_stream(culib.balanced(n, full, cmap, alt), full))
        best = (0,)
        for th in (64, 256, 512):
            for wg in (1, 2, 4, 8, 16, 32):
                waves = wg * th // 64
                if not 2 <= waves <= 32:
                    continue
                for ilp in (1, 2, 4, 8):
                    r = []
                    for k in range(4):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        e0.record(s)
                        culib.ck(culib.lib.cu_read(s.cuda_stream, buf.data_ptr(), buf.numel() // 4, out.data_ptr(), wg * n, th, ilp))
                        e1.record(s)
                        e1.synchronize()
                        r.append(buf.numel() * 4 / e0.elapsed_time(e1) / 1e9)
                    t = S.median(r[1:])
                    w('reqgen', n=n, alt=alt, threads=th, wg_per_cu=wg, waves_per_cu=waves, ilp=ilp, kb_in_flight_per_cu=waves * ilp, tb_s=t, gb_s_cu=1e3 * t / n)
                    best = max(best, (t, th, wg, ilp))
        print('REQ', n, 'alt' if alt else '', 'best %.2f TB/s' % best[0], 'threads/wg_per_cu/ilp', best[1:], flush=True)
w('done')
tel.terminate()
