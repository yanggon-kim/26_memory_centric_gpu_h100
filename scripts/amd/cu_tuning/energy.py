"""Energy per token from sustained confirm.py runs. usage: energy.py out.json sustained_*.jsonl
Window rules: >= 5 s, >= 5 accumulator updates inside the window, accumulator and integrated power within 10%. An arm needs >= 3 good windows."""
import bisect
import json
import statistics as S
import sys

UJ = 15.259                     # energy_accumulator resolution on MI300 (uJ per count)


def window(ts, en, pw, t0, t1, uj=UJ):
    """(energy_J, integrated_J, updates, seconds) over the samples inside [t0, t1]; None if there are fewer than 3 samples."""
    a, b = bisect.bisect_left(ts, t0), bisect.bisect_right(ts, t1)
    T, E, P = ts[a:b], en[a:b], pw[a:b]
    ch = [i for i in range(1, len(E)) if E[i] != E[i - 1]]
    if len(T) < 3 or len(ch) < 2:
        return None
    i, j = ch[0], ch[-1]                                    # start and end on an update, so no partial interval is counted
    dt = T[j] - T[i]
    ig = sum((P[k] + P[k + 1]) / 2 * (T[k + 1] - T[k]) for k in range(i, j))
    return (E[j] - E[i]) * uj * 1e-6, ig, len(ch), dt


def judge(w, t0, t1):
    if w is None:
        return 'no samples'
    e, ig, n, dt = w
    if t1 - t0 < 5:
        return 'short'
    if n < 5:
        return 'few updates'
    return 'ok' if ig > 0 and abs(e / ig - 1) <= 0.10 else 'disagree'


def main(out, paths):
    res = {}
    for p in paths:
        tr = [x for x in map(json.loads, open(p)) if x['kind'] == 'trial']
        tel = [x for x in map(json.loads, open(p.replace('.jsonl', '.telem.jsonl'))) if 't' in x and 'energy_accumulator' in x and x.get('current_socket_power') is not None]
        ts, en, pw = [x['t'] for x in tel], [x['energy_accumulator'] for x in tel], [x['current_socket_power'] for x in tel]
        for x in tr:
            w = window(ts, en, pw, x['t0'], x['t1'])
            v = judge(w, x['t0'], x['t1'])
            r = res.setdefault(f"{p.split('/')[-2].split('_')[2]} {p.split('/')[-1].split('_s')[0].replace('sustained_', '')} {x['arm']}", dict(w=[], bad=[]))
            if v == 'ok':
                watts = w[0] / w[3]
                r['w'].append(dict(watts=watts, j_tok=watts / x['tok_s'], ms=x['wall_ms'], agree=w[0] / w[1]))
            else:
                r['bad'].append(v)
    tab = {k: dict(windows=len(r['w']), rejected=r['bad'], ok=len(r['w']) >= 3, **({m: S.median(a[m] for a in r['w']) for m in ('watts', 'j_tok', 'ms', 'agree')} if r['w'] else {})) for k, r in res.items()}
    json.dump(tab, open(out, 'w'), indent=1)
    for k, r in tab.items():
        print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in r.items()})


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
