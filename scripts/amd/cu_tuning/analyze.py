"""Five-arm analysis of confirm.py outputs (login/devel CPU only; numpy).
usage: analyze.py <out.json> <confirm.jsonl> [...]     files of one GPU type may hold several cells and starts."""
import bisect
import collections
import json
import statistics as S
import sys

import numpy as np

SEED, NB = 20261013, 10000
MARGINS = (0.01, 0.03, 0.05, 0.10)


def load(path):
    """One engine start. Returns header dict or None if it has no finished trials."""
    d = [json.loads(l) for l in open(path)]
    env = next(x for x in d if x['kind'] == 'env')
    eng = next((x for x in d if x['kind'] == 'engine'), None)
    tr = [x for x in d if x['kind'] == 'trial']
    st = 'done' if any(x['kind'] == 'done' for x in d) else 'fatal' if any(x['kind'] == 'fatal' for x in d) else 'partial'
    return dict(path=path, env=env, eng=eng, trials=tr, status=st, variants={x['name']: x for x in d if x['kind'] == 'variant'})


def add_clock(run, telem=None):
    """Attach in-window [min, max] graphics and memory clock, mean power and sample count to every trial."""
    if telem is None:
        telem = [json.loads(l) for l in open(run['path'].replace('.jsonl', '.telem.jsonl'))]
    T = [x for x in telem if 'current_gfxclks' in x and 't' in x]
    ts = [x['t'] for x in T]
    for r in run['trials']:
        w = T[bisect.bisect_left(ts, r['t0']):bisect.bisect_right(ts, r['t1'])]
        g = [c for x in w for c in x['current_gfxclks'] if isinstance(c, (int, float)) and 0 < c < 10000]
        m = [x['current_uclk'] for x in w if isinstance(x.get('current_uclk'), (int, float))]
        p = [x['current_socket_power'] for x in w if isinstance(x.get('current_socket_power'), (int, float))]
        r['clk'] = dict(n=len(w), gmin=min(g), gmax=max(g), gmed=S.median(g), glo=sorted(g)[len(g) // 20], umin=min(m), umax=max(m), p=S.mean(p)) if g and m and p else None


def stream_gate(run, limit=2.5):
    """Drop arms whose stream failed the pre-trial contention test (design A3). Uses the recorded test, never step times."""
    bad = {}
    for nm, v in run['variants'].items():
        s = v['info'].get('stream_us')
        s = s[-1] if s and isinstance(s[0], list) else s
        if s and s[1] > limit * s[0]:
            bad[nm] = s
    s = (run['eng'] or {}).get('native_stream_us')
    if s and s[1] > limit * s[0]:
        bad['N_F'] = s
    run['trials'] = [t for t in run['trials'] if t['arm'] not in bad]
    return bad


def choice_gate(runs):
    """Later locks may replace single counts (repair). Keep an arm of a run only if its frozen choice equals the newest lock's."""
    new = max(runs, key=lambda r: r['env']['t'])['eng']['lock']['counts']
    sig = lambda c, n: json.dumps([c[n]['proj'], c[n]['attn']], sort_keys=True) if n in c else None
    out = []
    for r in runs:
        c, full = r['eng']['lock']['counts'], str(r['env']['cus'])
        drop = {t['arm'] for t in r['trials'] if t['arm'][0] in 'TXLPA' and (sig(c, full if t['arm'][0] == 'X' else t['arm'][2:].replace('F', full)) != sig(new, full if t['arm'][0] == 'X' else t['arm'][2:].replace('F', full)))}
        r['trials'] = [t for t in r['trials'] if t['arm'] not in drop]
        if drop:
            out.append(dict(path=r['path'], status='superseded choices dropped', arms=sorted(drop)))
    return out


def pair(runs, a, b, key='wall_ms'):
    """Per start: [(a_ms, b_ms)] of blocks holding both arms."""
    out = {}
    for s, r in enumerate(runs):
        by = collections.defaultdict(dict)
        for t in r['trials']:
            by[t['block']][t['arm']] = t[key]
        p = [(v[a], v[b]) for _, v in sorted(by.items()) if a in v and b in v]
        if p:
            out[s] = p
    return out


def ratio_ci(pairs, nb=NB):
    """Ratio of medians and hierarchical bootstrap 95% interval (starts, then blocks within a start)."""
    st = [np.array(p) for p in pairs.values()]
    al = np.concatenate(st)
    est = float(np.median(al[:, 0]) / np.median(al[:, 1]))
    rng = np.random.default_rng(SEED)
    if len({len(x) for x in st}) == 1:                     # equal block counts: vectorized
        x, m = np.stack(st), len(st[0])
        s = rng.integers(0, len(st), (nb, len(st)))
        md = np.median(x[s[..., None], rng.integers(0, m, (nb, len(st), m))].reshape(nb, -1, 2), 1)
        bs = md[:, 0] / md[:, 1]
    else:
        bs = np.empty(nb)
        for i in range(nb):
            x = np.concatenate([st[j][rng.integers(0, len(st[j]), len(st[j]))] for j in rng.integers(0, len(st), len(st))])
            m = np.median(x, 0)
            bs[i] = m[0] / m[1]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return dict(ratio=est, lo=float(lo), hi=float(hi), starts=len(st), pairs=int(len(al)), start_ratios=[float(np.median(p[:, 0]) / np.median(p[:, 1])) for p in st])


def verdict(r, m=0.05, min_starts=3, min_blocks=10):
    if r['starts'] < min_starts or r['pairs'] < min_starts * min_blocks:
        return 'incomplete'
    return 'pass' if r['hi'] <= 1 + m else 'fail' if r['lo'] > 1 + m else 'inconclusive'


def clock_gate(runs, arms):
    c = [t.get('clk') for r in runs for t in r['trials'] if t['arm'] in arms]
    if not c or any(x is None or x['n'] < 3 for x in c):
        return dict(ok=False, reason='missing samples')
    g, u = max(x['gmax'] for x in c) / min(x['gmin'] for x in c), max(x['umax'] for x in c) / min(x['umin'] for x in c)
    med = [x['gmed'] for x in c]
    return dict(ok=g <= 1.05 and u <= 1.05, gfx=round(g, 4), mem=round(u, 4), gfx_trial_medians=round(max(med) / min(med), 4))


def exact(runs, arm):
    t = [x for r in runs for x in r['trials'] if x['arm'] == arm]
    return dict(exact=sum(x['exact'] for x in t), trials=len(t))


def cell(runs, nb=NB):
    full = runs[0]['env']['cus']
    arms = sorted({t['arm'] for r in runs for t in r['trials']})
    counts = sorted({int(a.split('_')[1]) for a in arms if a[2:].isdigit()}, reverse=True)
    med = {}
    for a in arms:
        t = [x for r in runs for x in r['trials'] if x['arm'] == a]
        c = [x['clk'] for x in t if x.get('clk')]
        med[a] = dict(ms=S.median(x['wall_ms'] for x in t), tok_s=S.median(x['tok_s'] for x in t), gfx=S.median(x['gmed'] for x in c) if c else None,
                      power=S.median(x['p'] for x in c) if c else None, **exact(runs, a))
    q = {'tuning_full': ('T_F', 'S_F'), 'mask_control': ('M_F', 'S_F'), 'shipped_stream': ('N_F', 'S_F'), 'custom_full': ('T_F', 'L_F'), 'proj_only_full': ('P_F', 'T_F'), 'attn_only_full': ('A_F', 'T_F')}
    for n in counts:
        q.update({f'stock_{n}': (f'S_{n}', 'S_F'), f'practical_{n}': (f'T_{n}', 'S_F'), f'fair_{n}': (f'T_{n}', 'T_F'), f'frozen_{n}': (f'X_{n}', 'T_F'),
                  f'lib_fair_{n}': (f'L_{n}', 'L_F'), f'custom_{n}': (f'T_{n}', f'L_{n}'), f'proj_only_{n}': (f'P_{n}', 'T_F'), f'attn_only_{n}': (f'A_{n}', 'T_F'),
                  f'retune_{n}': (f'T_{n}', f'X_{n}'), f'grid_{n}': (f'G_{n}', 'S_F')})
    out = {}
    for k, (a, b) in q.items():
        p = pair(runs, a, b) if a in med and b in med else {}
        if p:
            r = ratio_ci(p, nb)
            r.update(arms=[a, b], clock=clock_gate(runs, (a, b)), verdict={f'{m:.0%}': verdict(r, m) for m in MARGINS})
            out[k] = r
    ok = [n for n in counts if out.get(f'fair_{n}', {}).get('verdict', {}).get('5%') == 'pass']
    return dict(gpu=runs[0]['env']['device'], full=full, model=runs[0]['eng']['model'], B=runs[0]['eng']['B'], L=runs[0]['eng']['L'], starts=[r['path'] for r in runs],
                arms=med, comparisons=out, smallest_pass=min(ok) if ok else None)


def main(out, paths, nb=NB):
    cells, bad = collections.defaultdict(list), []
    for p in paths:
        r = load(p)
        if r['status'] != 'done':
            bad.append(dict(path=p, status=r['status'], trials=len(r['trials'])))
            continue
        b = stream_gate(r)
        if b:
            bad.append(dict(path=p, status='arms dropped by the stream gate', arms=b))
        add_clock(r)
        cells[r['env']['device'], r['env']['cus'], r['eng']['model'], r['eng']['B'], r['eng']['L'], r['trials'][0]['steps']].append(r)
    for v in cells.values():
        bad += choice_gate(v)
    res = [cell(v, nb) for _, v in sorted(cells.items(), key=lambda kv: str(kv[0][:6]))]
    json.dump(dict(cells=res, excluded=bad), open(out, 'w'), indent=1)
    for c in res:
        print(f"\n## {c['gpu']} {c['model']} B{c['B']} L{c['L']}  S_F {c['arms']['S_F']['ms']:.3f} ms  T_F {c['arms']['T_F']['ms']:.3f} ms  smallest pass {c['smallest_pass']}")
        for k, r in c['comparisons'].items():
            print(f"  {k:16s} {100 * (r['ratio'] - 1):+7.2f}% [{100 * (r['lo'] - 1):+6.2f}, {100 * (r['hi'] - 1):+6.2f}] {r['verdict']['5%']:12s} clock {r['clock'].get('gfx')} {r['clock'].get('mem')} "
                  f"exact {c['arms'][r['arms'][0]]['exact']}/{c['arms'][r['arms'][0]]['trials']}")
    for b in bad:
        print('EXCLUDED', b)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
