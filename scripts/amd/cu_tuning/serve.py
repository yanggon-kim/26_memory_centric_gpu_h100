"""P5: mixed serving on one GPU. The same Poisson arrival trace is replayed in process for every arm; prefill and decode share the
stream, so a CU mask restricts both. Tuned arms use the frozen choices of each captured batch size (1, 8, 32) in pure-decode
graphs; prefill and mixed steps run stock kernels. Loads are fractions of the full stock arm's measured saturation."""
import argparse
import json
import random
import statistics as S
import time
import traceback

import torch

import common
import culib
import kernels
from confirm import choice
from engine import Bench, SEED, Variant

SIZES = (1, 8, 32)


def trace(kind, rate, dur, seed):
    """[(arrival s, prompt tokens, output tokens)]"""
    g = random.Random(seed)
    t, out = 0.0, []
    while True:
        t += g.expovariate(rate * (3 if kind == 'burst' and int(t) % 10 < 2 else 1))
        if t > dur:
            return out
        out.append((t, g.choice((1024, 4096)), g.choice((128, 256, 512)) if kind != 'long' else g.choice((1024, 2048))))


def pct(x, q):
    x = sorted(x)
    return x[min(len(x) - 1, int(q * len(x)))] if x else None


def replay(b, tr, limit):
    from vllm import SamplingParams
    eng, base = b.eng, b._uid + 1
    st, steps, i = {}, dict(decode=[0, 0.0], mixed=[0, 0.0], prefill=[0, 0.0]), 0
    rng = random.Random(SEED)
    prom = [[rng.randrange(10000) for _ in range(n)] for _, n, _ in tr]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    while i < len(tr) or eng.has_unfinished_requests():
        now = time.perf_counter() - t0
        if now > limit:
            break
        while i < len(tr) and tr[i][0] <= now:
            b._uid += 1
            eng.add_request(str(b._uid), {'prompt_token_ids': prom[i]}, SamplingParams(temperature=0, max_tokens=tr[i][2], ignore_eos=True, detokenize=False))
            st[str(b._uid)] = dict(arr=tr[i][0], n=0, t=[])
            i += 1
        if not eng.has_unfinished_requests():
            time.sleep(max(0.0, min(0.002, tr[i][0] - now)))
            continue
        pend = sum(1 for s in st.values() if s['n'] == 0)
        a = time.perf_counter()
        outs = eng.step()
        e = time.perf_counter()
        adv = first = 0
        for o in outs:
            s, n = st[o.request_id.split('-')[0]], len(o.outputs[0].token_ids)
            if n > s['n']:
                adv, first = adv + 1, first + (s['n'] == 0)
                s['n'] = n
                s['t'].append(e - t0)
        k = 'decode' if adv and not pend else 'prefill' if not adv or adv == first else 'mixed'
        steps[k][0] += 1
        steps[k][1] += e - a
    dur = time.perf_counter() - t0
    left = [str(x) for x in range(base, b._uid + 1) if str(x) in st and len(st[str(x)]['t']) < tr[x - base][2]]
    if left:
        eng.abort_request([r for r in list(eng.output_processor.request_states) if r.split('-')[0] in left], internal=True)
        while eng.has_unfinished_requests():
            eng.step()
    done = [(s, tr[int(k) - base]) for k, s in st.items() if k not in left]
    ttft = [s['t'][0] - s['arr'] for s, _ in done]
    tpot = [(s['t'][-1] - s['t'][0]) / max(1, len(s['t']) - 1) for s, _ in done]
    itl = [y - x for s, _ in done for x, y in zip(s['t'], s['t'][1:])]
    good = sum(1 for x, y in zip(ttft, tpot) if x <= 2.0 and y <= 0.05)
    return dict(offered=len(tr), submitted=i, completed=len(done), dur=dur, tok_s=sum(s['n'] for s in st.values()) / dur, goodput_req_s=good / dur, steps=steps,
                **{f'{nm}_p{int(q * 100)}': pct(v, q) for nm, v in (('ttft', ttft), ('tpot', tpot), ('itl', itl)) for q in (.5, .95, .99)})


def main(a):
    w = common.Out(a.out)
    full, cmap, tel = common.setup(w, a.out)
    locks = {B: json.load(open(({1: a.lock1, 32: a.lock32}.get(B) or a.lock).replace('{B}', str(B)))) for B in SIZES}
    try:
        kw = dict(compilation_config={'cudagraph_mode': 'FULL_DECODE_ONLY', 'cudagraph_capture_sizes': list(SIZES)}, max_num_batched_tokens=a.budget)
        b = Bench(a.model, max_batch=max(SIZES), max_len=a.max_len, mem=a.mem, **kw)
        biased = {(W.shape[1], W.shape[0]): bi is not None for _, W, bi in b.weights()}
        kernels.buffers(max(SIZES))
        arms = []
        for n in [full] + [int(x) for x in a.counts.split(',')]:
            idx = None if n == full else culib.balanced(n, full, cmap)
            m = None if n == full else n
            b.add(Variant(f'S_{n}', m, idx=idx))
            by = {B: choice(locks[B], n) for B in SIZES}
            for B in SIZES:
                kernels.prepare(by[B][0], B, biased)
            v = b.add(Variant(f'T_{n}', m, idx=idx, by_B=by))
            w('variant', name=v.name, info=v.info)
            arms += [f'S_{n}', f'T_{n}']
        b.activate(f'S_{full}')
        for _ in range(2):
            sat = replay(b, [(0.0, *x[1:]) for x in trace('sat', 50.0, 1.5, 1)], 60)
        cap = sat['completed'] / sat['dur']
        w('saturation', req_s=cap, **sat)
        rng = random.Random(SEED + a.start)
        for rnd in range(a.rounds):
            for kind, f in (('poisson', .4), ('poisson', .8), ('poisson', 1.2), ('burst', .6)):
                tr = trace(kind, f * cap, a.dur, SEED + 100 * a.start + rnd)
                o = arms[:]
                rng.shuffle(o)
                for x in o:
                    b.activate(x)
                    t0 = time.time()
                    r = replay(b, tr, a.dur * 3)
                    w('serve', arm=x, load=f, trace=kind, round=rnd, start=a.start, budget=a.budget, t0=t0, t1=time.time(), **r)
                    print('SERVE', x, kind, f, round(r['tok_s']), 'tpot', round(1e3 * (r['tpot_p50'] or 0), 1), 'ttft95', round(r['ttft_p95'] or 0, 2), r['steps'], flush=True)
        w('done')
    except Exception:
        w('fatal', error=traceback.format_exc()[-3000:])
        raise
    finally:
        tel.terminate()


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--model', default='7B')
    p.add_argument('--counts', required=True)
    p.add_argument('--budget', type=int, default=8192, help='max_num_batched_tokens')
    p.add_argument('--dur', type=float, default=20)
    p.add_argument('--rounds', type=int, default=2)
    p.add_argument('--start', type=int, default=0)
    p.add_argument('--max-len', type=int, default=8192)
    p.add_argument('--mem', type=float, default=0.75)
    p.add_argument('--lock', required=True, help='lock path with {B}')
    p.add_argument('--lock1', default='', help='separate lock for batch 1')
    p.add_argument('--lock32', default='', help='separate lock for batch 32')
    p.add_argument('--out', required=True)
    main(p.parse_args())
