"""A19: attention kernel before (gqa0) and after (gqa) the store-wait fix, same projections, in one engine.
For each CU count: random blocks over {old, new} x {no helper, arithmetic helper, heavy memory helper}. Reports distinct token
sequences and step time. At the full count there are no spare CUs, so only the no-helper level runs."""
import argparse
import collections
import json
import random
import statistics as S
import traceback

import common
import culib
import kernels
from confirm import choice
from engine import Bench, SEED, Variant
from sens import Helper

LV = {'absent': None, 'arith': (1, 0), 'cache': (2, 0), 'mem_max': (0, 0)}


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    lock = json.load(open(a.lock))
    try:
        b = Bench(a.model, max_batch=a.B, max_len=8192, mem=a.mem)
        biased = {(W.shape[1], W.shape[0]): bi is not None for _, W, bi in b.weights()}
        kernels.buffers(a.B)
        for n in [full] + [int(x) for x in a.counts.split(',')]:
            pr, at = choice(lock, n)
            assert at[0] == 'gqa'
            kernels.prepare(pr, a.B, biased)
            idx = None if n == full else culib.balanced(n, full, cmap)
            hp = None
            if n != full:
                rest = sorted(set(range(full)) - set(idx))
                hp = Helper(b.stream_for(Variant('h', len(rest), idx=rest))[0], len(rest) * 2)
            for k, g in (('old', 'gqa0'), ('new', 'gqa')):
                b.add(Variant(k, n, idx=idx, proj=pr, attn=(g,) + tuple(at[1:])))
                b.activate(k)
                for _ in range(3):
                    b.trial(a.L, settle=0)
            rng, seen, ms, cells = random.Random(SEED + a.start), collections.defaultdict(collections.Counter), collections.defaultdict(list), [(k, lv) for k in ('old', 'new') for lv in LV if hp or lv == 'absent']
            for blk in range(a.blocks):
                rng.shuffle(cells)
                for k, lv in cells:
                    b.activate(k)
                    r = b.trial(a.L, steps=a.steps, on_window=(lambda i: hp.finish() if i else hp.start(*LV[lv])) if LV[lv] else None)
                    r.pop('tokens')
                    seen[k, lv][r['token_sha']] += 1
                    ms[k, lv].append(r['wall_ms'])
                    w('race', n=n, kernel=k, level=lv, block=blk, **{x: r[x] for x in ('token_sha', 'wall_ms', 'steps')})
            for k, lv in sorted(seen):
                print('RACE', a.model, n, k, lv, 'trials', len(ms[k, lv]), 'distinct', len(seen[k, lv]), 'median_ms', round(S.median(ms[k, lv]), 3), flush=True)
            d = [y / x - 1 for x, y in zip(ms['old', 'absent'], ms['new', 'absent'])]
            print('COST', a.model, n, f'{100 * S.median(d):+.2f}%', flush=True)
            for k in ('old', 'new'):
                b.drop(k)
            del hp
        w('done')
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--B', type=int, default=8)
    p.add_argument('--L', type=int, default=4096)
    p.add_argument('--lock', required=True)
    p.add_argument('--counts', required=True)
    p.add_argument('--blocks', type=int, default=20)
    p.add_argument('--steps', type=int, default=60)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--mem', type=float, default=0.7)
    p.add_argument('--out', required=True)
    main(p.parse_args())
