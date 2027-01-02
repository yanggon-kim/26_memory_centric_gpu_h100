"""Mixed-serving summary. usage: serve_table.py out.json serve_*.jsonl
One value per (start, round); medians over all of them. Ratios are to T_full in the same start and round, so the same request trace."""
import collections
import json
import statistics as S
import sys

KEYS = ('tok_s', 'ttft_p50', 'ttft_p95', 'tpot_p50', 'tpot_p95', 'itl_p99')


def main(out, paths):
    d, res = collections.defaultdict(dict), []
    for p in paths:
        g = next(x for x in ('mi300x', 'mi325x', 'mi350x') if x in p)
        m = p.split('/serve_')[-1].split('_')[0]
        for l in open(p):
            r = json.loads(l)
            if r['kind'] == 'serve':
                d[g, m, r['budget'], r['trace'], r['load'], r['arm']][r['start'], r['round']] = r
    for k in sorted(d):
        v, full = d[k], d.get(k[:5] + ('T_256' if k[0] == 'mi350x' else 'T_304',), {})
        both = [x for x in v if x in full]
        res.append(dict(zip(('gpu', 'model', 'budget', 'trace', 'load', 'arm'), k), runs=len(v), starts=len({s for s, _ in v}), completed=sum(r['completed'] for r in v.values()), submitted=sum(r['submitted'] for r in v.values()),
                        **{q: S.median(r[q] for r in v.values()) for q in KEYS}, ratio={q: S.median(v[x][q] / full[x][q] for x in both) for q in KEYS} if both else {}))
        r = res[-1]
        print(*k, f"starts {r['starts']} runs {r['runs']} tok/s {r['tok_s']:.0f} tpot {1e3 * r['tpot_p50']:.1f} ms ttft95 {r['ttft_p95']:.2f} s | vs T_full", {q: round(x, 2) for q, x in r['ratio'].items()})
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
