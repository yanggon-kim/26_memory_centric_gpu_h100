"""P2/P3 confirmation: one fresh engine start of the five-arm comparison, choices read from a frozen lock only.
Arms: S_F (stock kernels, native stream free of the async-copy pipe stall), N_F (vLLM's own default stream, diagnostic),
M_F (stock, full-count mask: wrapper control), T_F, and at each n: S_n, X_n (T_F's choices), T_n, G_n (stock with the old
compute-unit grid override). Every block holds every arm once in random order."""
import argparse
import json
import os
import random
import traceback

import common
import culib
import hooks
import kernels
from engine import Bench, SEED, Variant


def choice(lock, n):
    c = lock['counts'][str(n)]
    return common.proj_load(c['proj']), common.tup(c['attn'])


def variants_of(lock, n):
    """Round-one (library only) choice and the two ablations of the final choice."""
    pr, at = choice(lock, n)
    e = lock['counts'][str(n)]
    lib = common.proj_load(e['lib_proj']) if e.get('lib_is', 'PSAS') == 'LIB' else {}
    return {'L': (lib, None), 'P': (pr, None), 'A': ({}, at)}


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    lock = json.load(open(a.lock))
    assert lock['full'] == full and lock['model'] == a.model and lock['B'] == a.B
    counts = [int(x) for x in a.counts.split(',')] if a.counts else [int(n) for n in lock['counts'] if int(n) != full]
    try:
        b = Bench(a.model, max_batch=a.B, max_len=a.max_len, mem=a.mem)
        biased = {(W.shape[1], W.shape[0]): bi is not None for _, W, bi in b.weights()}
        w('engine', model=a.model, B=a.B, L=a.L, start=a.start, attn=b.backend, async_scheduling=b.async_scheduling, lock=lock, counts=counts,
          native_stream_us=b.variants['startup'].info.get('stream_us'))
        names = []

        def add(name, n, pr=None, at=None, idx=None, cus=None):
            if pr:
                kernels.prepare(pr, a.B, biased)
            v = b.add(Variant(name, n, idx=idx, proj=pr or {}, attn=at, cus=cus))
            w('variant', name=name, n=n, idx=idx, info=v.info)
            names.append(name)
        kernels.buffers(a.B)
        tf = choice(lock, full)
        add('S_F', None)
        add('M_F', full, idx=culib.balanced(full, full, cmap))
        add('T_F', None, *tf)
        old = json.load(open(a.also)) if a.also else None
        if old:
            add('O_F', None, *choice(old, full))
        abl = [x for x in a.ablate.split(',') if x]
        for k in abl:
            add(f'{k}_F', None, *variants_of(lock, full)[k])
        for n in counts:
            idx = culib.balanced(n, full, cmap, alt=True) if a.alt else culib.balanced(n, full, cmap)
            keep = a.arms.split(',') if a.arms else ['S', 'X', 'T', 'G']
            if 'S' in keep:
                add(f'S_{n}', n, idx=idx)
            if 'X' in keep:
                add(f'X_{n}', n, *tf, idx=idx)
            if 'T' in keep:
                add(f'T_{n}', n, *choice(lock, n), idx=idx)
            if old and str(n) in old['counts']:
                add(f'O_{n}', n, *choice(old, n), idx=idx)
            for k in abl:
                add(f'{k}_{n}', n, *variants_of(lock, n)[k], idx=idx)
            if 'G' in keep and n in common.GRID[full]:
                add(f'G_{n}', n, idx=idx, cus=n)
        if not a.no_native:
            b.variants['N_F'] = b.variants['startup']
            names.append('N_F')
        for x in names:
            b.activate(x)
            for _ in range(3):
                r = b.trial(a.L, settle=0)
            r.pop('tokens')
            w('warmup', arm=x, **r)
        rng, ref = random.Random(SEED + 1000 * a.start + a.L), None
        b.activate('S_F')
        ref = b.trial(a.L, steps=a.steps, settle=a.settle)['tokens']
        w('reference', tokens=ref)
        for blk in range(a.blocks):
            o = names[:]
            rng.shuffle(o)
            for pos, x in enumerate(o):
                b.activate(x)
                r = b.trial(a.L, steps=a.steps, settle=a.settle)
                t = r.pop('tokens')
                div = [next((i for i, (p, q) in enumerate(zip(s, u)) if p != q), None) for s, u in zip(t, ref)]
                w('trial', arm=x, start=a.start, block=blk, pos=pos, exact=t == ref, first_div=div, **r)
        w('done')
        print('CONFIRM DONE', flush=True)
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
    p.add_argument('--counts', default='')
    p.add_argument('--start', type=int, required=True)
    p.add_argument('--blocks', type=int, default=10)
    p.add_argument('--steps', type=int, default=20)
    p.add_argument('--settle', type=float, default=0.3)
    p.add_argument('--arms', default='', help='comma list of arm letters to keep, e.g. S,T (full arms always run)')
    p.add_argument('--ablate', default='', help='extra arms: L library-only round one, P projections only, A attention only')
    p.add_argument('--also', default='', help='second lock: adds its choice as arm O_n at every count (selection runs only)')
    p.add_argument('--max-len', type=int, default=8192)
    p.add_argument('--mem', type=float, default=0.75)
    p.add_argument('--no-native', action='store_true', help='leave out the diagnostic N_F arm (A23)')
    p.add_argument('--alt', action='store_true', help='second balanced placement')
    p.add_argument('--lock', required=True)
    p.add_argument('--out', required=True)
    main(p.parse_args())
