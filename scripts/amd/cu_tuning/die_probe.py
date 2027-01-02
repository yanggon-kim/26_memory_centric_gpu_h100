"""A27: does one die finish its equal share of the reads later than the others? Per die: alone, and with all dies running."""
import argparse
import collections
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
buf = torch.zeros(6 << 28, dtype=torch.int32, device='cuda')
out = torch.zeros(1 << 12, dtype=torch.int32, device='cuda')
rec = torch.zeros(4096, dtype=torch.int32, device='cuda')


def fin(s, groups, kb):
    """median over launches of {die: (mean us, last us)} and GB/s of the whole launch"""
    r, bw = collections.defaultdict(list), []
    for i in range(7):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(s)
        culib.ck(lib.loc_fin(vp(s.cuda_stream), groups, 512, vp(buf.data_ptr()), kb, vp(rec.data_ptr()), vp(out.data_ptr())))
        e1.record(s)
        torch.cuda.synchronize()
        if i:
            bw.append(groups * kb * 1024 / e0.elapsed_time(e1) / 1e6)
            v = rec.cpu().tolist()[:2 * groups]
            d = collections.defaultdict(list)
            for t, x in zip(v[::2], v[1::2]):
                d[x].append(t / 100)
            for x, t in d.items():
                r[x].append((S.mean(t), max(t)))
    return {x: (round(S.median(m for m, _ in v), 1), round(S.median(l for _, l in v), 1)) for x, v in sorted(r.items())}, S.median(bw)


# waves per group is passed in lanes below; 8 waves, one group per CU
_raw = lib.loc_fin
lib.loc_fin = lambda st, g, th, b, kb, r, o: _raw(st, g, th // 64, b, kb, r, o)
for n in ((128, 160, 304) if full == 304 else (128, 192, 256)):
    idx = culib.balanced(n, full, cmap)
    s = torch.cuda.ExternalStream(culib.raw_stream(idx, full))
    d, bw = fin(s, n, 16384)
    w('all', n=n, per_die=d, gb_s=bw)
    print('DIE all', n, f'{bw / 1e3:.2f} TB/s, die: (mean us, last us)', d, flush=True)
    for x in list(range(8)) + [0]:
        t = torch.cuda.ExternalStream(culib.raw_stream([i for i in idx if cmap[i] >> 8 == x], full))
        g = sum(cmap[i] >> 8 == x for i in idx)
        d, bw = fin(t, g, 16384)
        w('alone', n=n, die=x, per_die=d, gb_s=bw)
        print('DIE alone', n, x, f'{bw:.0f} GB/s, {bw / g:.1f} per CU', d, flush=True)
w('done')
tel.terminate()
