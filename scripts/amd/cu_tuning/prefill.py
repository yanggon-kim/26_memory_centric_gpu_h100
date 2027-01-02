"""Prefill time at reduced CU counts, from the confirmation trials. usage: prefill.py out.json confirm_*.jsonl
Prefill steps run stock kernels in every arm except that the CU mask applies, so S arms are used. Median of per-start medians."""
import collections
import json
import statistics as S
import sys

d = collections.defaultdict(lambda: collections.defaultdict(list))
for p in sys.argv[2:]:
    eng = None
    for l in open(p):
        r = json.loads(l)
        if r['kind'] == 'engine':
            eng = r
        elif r['kind'] == 'trial' and eng and r.get('prefill_ms'):
            g = next(x for x in ('mi300x', 'mi325x', 'mi350x') if x in p)
            d[g, eng['model'], eng['B'], eng['L']][r['variant'], eng['start']].append(r['prefill_ms'])
out = []
for k in sorted(d):
    by = collections.defaultdict(list)
    for (v, s), x in d[k].items():
        by[v].append(S.median(x))
    ms = {v: S.median(x) for v, x in by.items() if v.startswith('S_')}
    f = ms.get('S_F')
    if f:
        out.append(dict(gpu=k[0], model=k[1], B=k[2], L=k[3], starts=len(by['S_F']), ms=ms, slowdown={v[2:]: x / f for v, x in ms.items() if v != 'S_F'}))
        print(k, f'full {f:.0f} ms', {n: round(x, 2) for n, x in out[-1]['slowdown'].items()}, 'starts', out[-1]['starts'])
json.dump(out, open(sys.argv[1], 'w'), indent=1)
