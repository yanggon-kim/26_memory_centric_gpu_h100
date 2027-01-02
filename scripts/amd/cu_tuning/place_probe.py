"""A25: do `n` workgroups on `n` enabled CUs land one per CU? If a shader engine has fewer CUs than the dispatcher expects, some CUs get two
groups and others none, and a one-group-per-CU kernel takes up to twice as long on them. Also times plain reads (pf mode 0) per placement."""
import argparse
import collections
import ctypes
import json
import statistics as S

import torch

import common
import culib

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
a = p.parse_args()
w = common.Out(a.out)
full, cmap, tel = common.setup(w, a.out)
pf = ctypes.CDLL(f'{culib.BIN}/libpf_lib.so')
vp = ctypes.c_void_p
buf = torch.zeros(1 << 30, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 12, dtype=torch.int32, device='cuda')
rec = culib.rec_buffer()
by = collections.defaultdict(lambda: collections.defaultdict(list))
for i, k in sorted(cmap.items()):
    by[k >> 8][k >> 5 & 7].append(i)
SE = sorted(by[0])
print('CUs per shader engine, XCD 0:', {s: len(by[0][s]) for s in SE}, 'all XCDs:', [[len(by[x][s]) for s in SE] for x in sorted(by)], flush=True)


def place(per_se):
    """per_se: CUs taken from each shader engine of every XCD; None when an engine is too small."""
    o = []
    for x in by:
        for s, c in zip(SE, per_se):
            if len(by[x][s]) < c:
                return None
            o += by[x][s][:c]
    return sorted(o)


def occupancy(st, groups, threads):
    used, worst = [], []
    for _ in range(8):
        rec.zero_()
        torch.cuda.synchronize()
        culib.ck(culib.lib.cu_marker(st, rec.data_ptr(), groups, threads, 20000))
        torch.cuda.synchronize()
        r = rec.cpu().tolist()[:2 * groups]
        c = collections.Counter(((x & 15), h >> 12 & 15, h >> 8 & 15) for h, x in zip(r[::2], r[1::2]))
        used.append(len(c))
        worst.append(max(c.values()))
    return S.median(used), S.median(worst)


def read(s, grid, waves, u):
    r = []
    for _ in range(6):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(s)
        culib.ck(pf.pf_run(vp(s.cuda_stream), 0, u, grid, waves, vp(buf.data_ptr()), ctypes.c_size_t(4 << 20), 1, 0, vp(out.data_ptr())))
        e1.record(s)
        e1.synchronize()
        r.append((4 << 30) / e0.elapsed_time(e1) / 1e9)
    return S.median(r[1:])


k = len(SE)
tests = []
for per in ([16, 17, 18, 19, 20, 21, 22, 24] if full == 304 else [12, 14, 15, 16, 17, 18, 20, 24]):
    base, extra = divmod(per, k)
    if extra == 0:
        tests.append([base] * k)
    else:                                     # every rotation of the engines that take one more
        tests += [[base + ((s - r) % k < extra) for s in range(k)] for r in range(k)]
for t in tests:
    idx = place(t)
    if idx is None:
        print('SKIP', t, flush=True)
        continue
    n = len(idx)
    s = torch.cuda.ExternalStream(culib.raw_stream(idx, full))
    o = {f'{wv}w': occupancy(s.cuda_stream, n, wv * 64) for wv in (4, 8, 16)}
    o['2x4w'] = occupancy(s.cuda_stream, 2 * n, 256)
    bw = {f'{g}x{wv}w{u}u': round(read(s, g * n, wv, u), 2) for g, wv, u in ((1, 8, 2), (1, 16, 1), (2, 8, 1), (2, 8, 2), (4, 4, 2))}
    w('place', n=n, per_se=t, occupancy=o, tb_s=bw)
    print('PLACE', n, t, 'CUs used / most groups on one CU:', json.dumps(o), 'TB/s', json.dumps(bw), flush=True)
w('done')
tel.terminate()
