"""Summary of quality.py runs: NLL change against stock full, next-token agreement, strict logit gate. usage: quality_table.py out.json files..."""
import json
import statistics as S
import sys
if len(sys.argv) < 3 or not sys.argv[1].endswith('.json'):        # the first argument is overwritten
    sys.exit('usage: quality_table.py out.json files...')
T = {}
for p in sys.argv[2:]:
    c = T.setdefault('/'.join(p.split('/')[-2:]), {})
    for l in open(p):
        x = json.loads(l)
        if x['kind'] == 'nll':
            v = c.setdefault(x['variant'], dict(nll=[], agree=[], gate=[]))
            v['nll'] += x['seq_nll']
            v['agree'] += x['agree']
        elif x['kind'] == 'logits' and x['ref'] == 'S_F':
            c.setdefault(x['variant'], dict(nll=[], agree=[], gate=[]))['gate'].append(bool(x['passed']))
out = {}
for p, c in T.items():
    for v, r in c.items():
        if r['nll']:
            d = [a - b for a, b in zip(r['nll'], c['S_F']['nll'])]
            out.setdefault(p, {})[v] = dict(seqs=len(d), nll=S.mean(r['nll']), d_nll=S.mean(d), d_max=max(map(abs, d)), nll_pass=abs(S.mean(d)) <= 0.01, agree=S.mean(r['agree']), strict=f"{sum(r['gate'])}/{len(r['gate'])}")
            print(p, v, {a: (round(b, 5) if isinstance(b, float) else b) for a, b in out[p][v].items()})
json.dump(out, open(sys.argv[1], 'w'), indent=1)
