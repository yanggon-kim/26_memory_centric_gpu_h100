"""A23 diagnosis of the two MI350X 14B failures. usage: diag14b.py nf|hang   (one process per test, run with a step time limit)
nf:   14B B32, stock kernels only: capture stock variants, then replay vLLM's own startup graph. A fault here involves none of our kernels.
hang: 14B-shaped B64 projections on 128 CUs: one candidate at a time, its name is printed before it runs."""
import sys
import time

import torch

import common
import culib
import hooks
import kernels
from engine import Bench, Variant
from tune import graph_ms


def mem(s):
    f, t = torch.cuda.mem_get_info()
    print('MEM', s, f'free {f / 1e9:.1f} GB reserved {torch.cuda.memory_reserved() / 1e9:.1f} allocated {torch.cuda.memory_allocated() / 1e9:.1f}', flush=True)


class Null:
    def __call__(self, *a, **k):
        pass


if sys.argv[1] == 'nf':
    full, cmap, tel = common.setup(Null(), sys.argv[2])
    try:
        b = Bench('14B', max_batch=32, max_len=8192, mem=0.75)
        mem('engine')
        print('NF before any capture', round(b.trial(4096, settle=0)['wall_ms'], 2), flush=True)
        for n in (192, 128):
            b.add(Variant(f'S_{n}', n, idx=culib.balanced(n, full, cmap)))
            mem(f'captured S_{n}')
            b.activate('startup')
            print('NF after capture of', n, 'graph only:', round(b.trial(4096, settle=0)['wall_ms'], 2), flush=True)
            b.activate(f'S_{n}')
            print('S', n, round(b.trial(4096, settle=0)['wall_ms'], 2), flush=True)
            mem(f'ran S_{n}')
            b.activate('startup')
            print('NF after running', n, round(b.trial(4096, settle=0)['wall_ms'], 2), flush=True)
        print('NF TEST PASSED', flush=True)
    finally:
        tel.terminate()
else:
    full, cmap, tel = common.setup(Null(), sys.argv[2])
    try:
        i, o, B, n = 5120, 5120, 64, 128
        kernels.buffers(B)
        W = [torch.randn(o, i, device='cuda', dtype=torch.bfloat16) for _ in range(16)]
        X = torch.randn(B, i, device='cuda', dtype=torch.bfloat16)
        st = torch.cuda.ExternalStream(culib.raw_stream(culib.balanced(n, full, cmap), full))
        for c in kernels.gemm_candidates(i, o, B, False, [256, 192, 128]):
            if c[0] in ('stock',):
                continue
            print('TRY', c, end=' ', flush=True)
            t = time.time()
            for _ in range(5):
                r = graph_ms(st, lambda: [hooks.GEMM[c[0]](X, w, None, c[1:]) for w in W], 3)
            print('OK', round(r, 3), f'{time.time() - t:.1f}s', flush=True)
        print('HANG TEST PASSED', flush=True)
    finally:
        tel.terminate()
