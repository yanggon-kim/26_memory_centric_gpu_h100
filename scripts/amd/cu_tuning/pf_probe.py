"""A24: which resource caps HBM reads per CU, and can an L2 prefetch that skips L1 raise it? Reads only, no arithmetic."""
import argparse
import ctypes
import statistics as S

import torch

import common
import culib

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
a = p.parse_args()
w = common.Out(a.out)
full, cmap, tel = common.setup(w, a.out)
lib = ctypes.CDLL(f'{culib.BIN}/libpf_lib.so')
GB = 4
buf = torch.zeros(GB << 28, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 12, dtype=torch.int32, device='cuda')
kb = GB << 20
vp = ctypes.c_void_p


def t(s, m, u, grid, waves, dist=1, cyc=0, reps=4, size=kb):
    r = []
    for _ in range(reps):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(s)
        culib.ck(lib.pf_run(vp(s.cuda_stream), m, u, grid, waves, vp(buf.data_ptr()), ctypes.c_size_t(size), dist, cyc, vp(out.data_ptr())))
        e1.record(s)
        e1.synchronize()
        r.append(e0.elapsed_time(e1))
    return S.median(r[1:])


near = {304: [160]}.get(full, [192])
for n in [16, 64, full // 2] + near + [full]:
    s = torch.cuda.ExternalStream(culib.raw_stream(culib.balanced(n, full, cmap), full))
    if n == 16:
        w('latency', ns=1e6 * t(s, 8, 1, 1, 1) / 20000)
        print('LAT idle HBM %.0f ns' % (1e6 * t(s, 8, 1, 1, 1) / 20000), flush=True)
    best = {}
    for m in range(8):
        for waves in (2, 4, 8):
            for per in (1, 2, 4, 8):
                if not 4 <= waves * per <= 32:
                    continue
                for u in (1, 2, 4):
                    for cyc in (0, 1):
                        for dist in ((1, 2, 4, 8) if 1 <= m <= 3 else (1,)):
                            tb = kb * 1024 / t(s, m, u, n * per, waves, dist, cyc, 3 if n > 16 else 2, kb if n > 64 else kb // 4) / 1e9
                            if n <= 64:
                                tb /= 4
                            w('pf', n=n, mode=m, waves=waves, per=per, u=u, cyc=cyc, dist=dist, tb_s=tb)
                            best[m] = max(best.get(m, (0,)), (tb, waves, per, u, cyc, dist))
    for m, b in best.items():
        print(f'PF n={n} mode={m} {b[0]:.2f} TB/s {1e3 * b[0] / n:.1f} GB/s/CU  waves/per/u/cyc/dist {b[1:]}', flush=True)
w('done')
tel.terminate()
