"""Bandwidth sensitivity summary. usage: sens_table.py out.json sens_*.jsonl
Step time of each helper level over the arithmetic-only helper (same power and occupancy, little memory traffic); paired by block, median."""
import collections
import json
import statistics as S
import sys

d = collections.defaultdict(lambda: collections.defaultdict(dict))
for p in sys.argv[2:]:
    g = next(x for x in ('mi300x', 'mi325x', 'mi350x') if x in p)
    m = p.split('/sens_')[-1].split('_')[0]
    for i, l in enumerate(open(p)):
        r = json.loads(l)
        if 'level' in r and 'wall_ms' in r:
            d[g, m, r['n']][r['level']][p, r['block']] = r
out = []
for k in sorted(d):
    v, base = d[k], d[k]['arith']
    row = dict(gpu=k[0], model=k[1], n=k[2], levels={})
    for lv, x in v.items():
        both = [b for b in x if b in base]
        bw = [c['read_tb_s'] for c in (q.get('ceilings') or q.get('ceil') or {} for q in x.values()) if 'read_tb_s' in c]
        row['levels'][lv] = dict(ms=S.median(q['wall_ms'] for q in x.values()), vs_arith=S.median(x[b]['wall_ms'] / base[b]['wall_ms'] for b in both), read_tb_s=S.median(bw) if bw else None, blocks=len(x))
    out.append(row)
    print(k, {lv: (round(q['ms'], 2), f"{100 * (q['vs_arith'] - 1):+.1f}%", q['read_tb_s'] and round(q['read_tb_s'], 2)) for lv, q in row['levels'].items()})
json.dump(out, open(sys.argv[1], 'w'), indent=1)
