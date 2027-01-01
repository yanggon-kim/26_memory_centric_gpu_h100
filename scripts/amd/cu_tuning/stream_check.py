"""Does the contention test predict decoder stalls? Stock 1.5B B8 decode on many streams per count, each tested first.
A stalled stream shows a far larger step time than another stream with the same mask."""
import argparse

import torch

import common
import culib
from engine import Bench, Variant

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--dedicated', type=int, default=1)
a = p.parse_args()
w = common.Out(a.out)
full, cmap, tel = common.setup(w, a.out)
b = Bench('1.5B', mem=0.5, dedicated_copy=bool(a.dedicated))
waiter = b.waiter or b.runner._get_or_create_async_output_copy_stream()
w('head', dynq=__import__('os').environ.get('DEBUG_HIP_DYNAMIC_QUEUES'), dedicated=a.dedicated, default_us=culib.contention(b.default_stream, waiter, full))
k = 0
for rnd in range(3):
    for n in (None, full, full * 3 // 4 // 32 * 32, full // 2):
        for _ in range(2):
            idx = culib.balanced(n, full, cmap) if n else None
            s = torch.cuda.ExternalStream(culib.raw_stream(idx, full)) if n else torch.cuda.Stream()
            b.stream_for = lambda v, s=s: (s, None)
            c = culib.contention(s, waiter, full)
            b.add(Variant(f'v{k}', n, idx=idx))
            ms = [b.trial(4096, settle=0)['wall_ms'] for _ in range(2)]
            w('check', k=k, n=n, us=c, ms=ms)
            print('CHECK', k, n, [round(x, 2) for x in c], [round(x, 2) for x in ms], flush=True)
            k += 1
tel.terminate()
w('done')
