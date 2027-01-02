"""A26: latency from each die to each 4 KB page position, then reads restricted to near, far and mixed pages."""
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
lib = ctypes.CDLL(f'{culib.BIN}/libloc_lib.so')
vp = ctypes.c_void_p
raw = torch.zeros((8 << 30) + (2 << 20), dtype=torch.uint8, device='cuda')
base = (raw.data_ptr() + (2 << 20) - 1) & ~((2 << 20) - 1)
ticks = torch.zeros(512, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 12, dtype=torch.int32, device='cuda')
ctr = torch.zeros(8, dtype=torch.int32, device='cuda')
lat = {}
for half, first in (('A', 0), ('B', 2048)):
    for x in range(8):
        s = torch.cuda.ExternalStream(culib.raw_stream([next(i for i, k in sorted(cmap.items()) if k >> 8 == x)], full))
        culib.ck(lib.loc_lat(vp(s.cuda_stream), vp(base), first, 2048, 512, 200, vp(ticks.data_ptr())))
        torch.cuda.synchronize()
        lat[half, x] = [t * 10 / 200 for t in ticks.cpu().tolist()]
        w('lat', half=half, xcc=x, ns=lat[half, x])
        v = sorted(lat[half, x])
        print(f'LATMAP {half} xcc {x} ns p5 {v[25]:.0f} median {v[256]:.0f} p95 {v[486]:.0f}  first 32 pages:', [round(t) for t in lat[half, x][:32]], flush=True)
A = torch.tensor([lat['A', x] for x in range(8)])
B = torch.tensor([lat['B', x] for x in range(8)])
A, B = A - A.mean(1, keepdim=True), B - B.mean(1, keepdim=True)
c = [float(torch.corrcoef(torch.stack([A[x], B[x]]))[0, 1]) for x in range(8)]
w('repeat', corr=c)
print('REPEAT correlation of the page map between two disjoint 4 GB halves, per die:', [round(x, 2) for x in c], flush=True)
M = A + B
M = M - M.mean(0, keepdim=True)
near = torch.zeros(8, 512, dtype=torch.int32)
far = torch.zeros(8, 512, dtype=torch.int32)
for x in range(8):                                     # 128 nearest and farthest positions (of 512) for each die
    o = M[x].argsort().tolist()
    near[x, :128] = torch.tensor(sorted(o[:128]))
    far[x, :128] = torch.tensor(sorted(o[-128:]))
mix = torch.stack([torch.arange(128) * 4 + x % 4 for x in range(8)])
mixed = torch.zeros(8, 512, dtype=torch.int32)
mixed[:, :128] = mix
print('COVER distinct positions in the near lists', len(set(near[:, :128].flatten().tolist())), 'of 512', flush=True)
for n in (64, full // 2, 160 if full == 304 else 192, full):
    s = torch.cuda.ExternalStream(culib.raw_stream(culib.balanced(n, full, cmap), full))
    for nm, l in (('near', near), ('far', far), ('mixed', mixed)):
        ls, best = l.cuda(), (0,)
        for waves, per in ((4, 1), (4, 2), (4, 4), (8, 1), (8, 2)):
            for u in (1, 2, 4):
                R, r = n * per // 8, []
                steps = 128 * 4096 // (waves // 4 * u) // R
                byt = 8 * R * (steps // 2 * 2) * u * waves * 1024
                for _ in range(4):
                    ctr.zero_()
                    torch.cuda.synchronize()
                    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    e0.record(s)
                    culib.ck(lib.loc_read(vp(s.cuda_stream), u, n * per, waves, vp(base), vp(ls.data_ptr()), 128, R, 0, 4096, vp(ctr.data_ptr()), vp(out.data_ptr())))
                    e1.record(s)
                    e1.synchronize()
                    r.append(byt / e0.elapsed_time(e1) / 1e9)
                tb, even = S.median(r[1:]), ctr.cpu().tolist() == [R] * 8
                w('loc', n=n, pages=nm, waves=waves, per=per, u=u, tb_s=tb, even=even)
                best = max(best, (tb, waves, per, u, even))
        print(f'LOC n={n} {nm} {best[0]:.2f} TB/s {1e3 * best[0] / n:.1f} GB/s/CU waves/per/u/even-over-dies {best[1:]}', flush=True)
w('done')
tel.terminate()
