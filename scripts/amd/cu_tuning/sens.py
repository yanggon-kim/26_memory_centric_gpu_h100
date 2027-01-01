"""P4: bandwidth sensitivity. The victim decoder (T_n) keeps its CU mask; an owned helper runs on the complementary CUs.
Each level records complete step time, helper traffic during the timed window, and the victim's own streaming and FMA ceilings
under the same load. Reported as a contention response, not as hardware bandwidth scaling."""
import argparse
import ctypes
import json
import random
import time
import traceback

import torch

import common
import culib
import kernels
from confirm import choice
from engine import Bench, SEED, Variant

P, I, L = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
LEVELS = {'absent': None, 'arith': (1, 0), 'cache': (2, 0), 'mem_low': (0, 400), 'mem_mid': (0, 100), 'mem_high': (0, 25), 'mem_max': (0, 0)}


class Helper:
    def __init__(self, stream, grid):
        self.lib = ctypes.CDLL(f'{culib.BIN}/libhp_lib.so')
        self.lib.hp_start.argtypes = [P, P, ctypes.c_size_t, I, I, P, P, L, P, I]
        self.lib.hp_host.argtypes = [ctypes.c_size_t, P]
        h = ctypes.c_void_p()
        culib.ck(self.lib.hp_host(8 * (grid + 8), ctypes.byref(h)))
        self.stop = ctypes.c_int.from_address(h.value)
        self.h, self.grid, self.stream = h.value, grid, stream
        self.cnt = (ctypes.c_ulonglong * grid).from_address(h.value + 64)
        self.buf = torch.ones(2 << 28, dtype=torch.int32, device='cuda')
        self.out = torch.zeros(1024, dtype=torch.int32, device='cuda')

    def start(self, mode, gap):
        self.stop.value = 0
        for i in range(self.grid):
            self.cnt[i] = 0
        culib.ck(self.lib.hp_start(self.stream.cuda_stream, self.buf.data_ptr(), self.buf.numel() // 4, mode, gap, self.h, self.h + 64, 800_000_000, self.out.data_ptr(), self.grid))

    def read(self):
        return time.perf_counter(), sum(self.cnt) * 16384

    def finish(self):
        self.stop.value = 1
        self.stream.synchronize()


def ceilings(s, n, buf, out):
    r = {}
    for k, f in (('read_tb_s', lambda: culib.lib.cu_read(s.cuda_stream, buf.data_ptr(), buf.numel() // 4, out.data_ptr(), 4 * n, 256, 4)),
                 ('fma_tflops', lambda: culib.lib.cu_fma(s.cuda_stream, out.data_ptr(), 32 * n, 256, 5000))):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        culib.ck(f())
        e0.record(s)
        for _ in range(4):
            culib.ck(f())
        e1.record(s)
        e1.synchronize()
        ms = e0.elapsed_time(e1) / 4
        r[k] = buf.numel() * 4 / ms / 1e9 if k == 'read_tb_s' else 32 * n * 256 * 5000 * 16 / ms / 1e9
    return r


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    lock = json.load(open(a.lock))
    try:
        b = Bench(a.model, max_batch=a.B, max_len=a.max_len, mem=a.mem)
        biased = {(W.shape[1], W.shape[0]): bi is not None for _, W, bi in b.weights()}
        kernels.buffers(a.B)
        for n in map(int, a.counts.split(',')):
            pr, at = choice(lock, n)
            kernels.prepare(pr, a.B, biased)
            idx = culib.balanced(n, full, cmap)
            rest = sorted(set(range(full)) - set(idx))
            v = b.add(Variant(f'T_{n}', n, idx=idx, proj=pr, attn=at, mark=True))
            hv = Variant('h', len(rest), idx=rest)
            hs, hlog = b.stream_for(hv)
            # the helper must not share a pipe with the victim either: its long kernel would stall every victim launch
            hp = Helper(hs, len(rest) * 2)
            rec = culib.rec_buffer()
            seen_h = culib.probe(hs.cuda_stream, rec)
            sites, _ = b.placement(a.L) if b.activate(f'T_{n}') is None else None
            w('proof', n=n, helper_cus=len(seen_h), helper_intended=sorted(seen_h) == sorted(cmap[i] for i in rest), helper_log=hlog,
              victim={s: sorted(k) == sorted(cmap[i] for i in idx) for s, k in sites.items()}, disjoint=all(not set(k) & set(seen_h) for k in sites.values()))
            b.drop(f'T_{n}')
            v = b.add(Variant(f'T_{n}', n, idx=idx, proj=pr, attn=at))
            b.activate(v.name)
            buf, out = torch.ones(1 << 29, dtype=torch.int32, device='cuda'), torch.zeros(1 << 20, device='cuda')
            for _ in range(3):
                b.trial(a.L, settle=0)
            rng, ref = random.Random(SEED + a.start), None
            for blk in range(-1, a.blocks):
                o = list(LEVELS)
                rng.shuffle(o)
                for lv in o:
                    m = {}

                    def win(k):
                        if k == 0:
                            if LEVELS[lv]:
                                hp.start(*LEVELS[lv])
                            m['a'] = hp.read()
                        else:
                            m['b'] = hp.read()
                            if LEVELS[lv]:
                                hp.finish()
                    r = b.trial(a.L, steps=a.steps, on_window=win)
                    t = r.pop('tokens')
                    ref = ref or t
                    if LEVELS[lv]:
                        hp.start(*LEVELS[lv])
                        time.sleep(0.02)
                    c = ceilings(v.stream, n, buf, out)
                    hp.finish()
                    w('sens', victim=n, level=lv, block=blk, warm=blk < 0, exact=t == ref, helper_tb_s=(m['b'][1] - m['a'][1]) / (m['b'][0] - m['a'][0]) / 1e12 if LEVELS[lv] and LEVELS[lv][0] != 1 else 0.0,
                      helper_iters=m['b'][1] // 16384, **c, **r)
                    print('SENS', n, blk, lv, round(r['wall_ms'], 3), {k: round(x, 2) for k, x in c.items()}, flush=True)
            del buf, hp
            b.drop(v.name)
        w('done')
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--B', type=int, required=True)
    p.add_argument('--L', type=int, default=4096)
    p.add_argument('--counts', required=True)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--blocks', type=int, default=10)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--max-len', type=int, default=8192)
    p.add_argument('--mem', type=float, default=0.7)
    p.add_argument('--lock', required=True)
    p.add_argument('--out', required=True)
    main(p.parse_args())
