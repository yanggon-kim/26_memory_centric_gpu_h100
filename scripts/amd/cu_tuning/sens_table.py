"""Bandwidth sensitivity summary. usage: sens_table.py out.json sens_*.jsonl
Step time of each helper level over no helper and over the arithmetic helper, paired by block, median of per-start medians.
Gate (A22): a (start, count) whose arithmetic level is >= 1.5x its no-helper level is rejected: the helper shares a hardware pipe
with the decoder, which slows launches (1.6-4.7x), and says nothing about bandwidth."""
import collections
import json
import statistics as S
import sys

GATE = 1.5


def main(out, paths):
    d = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    for p in paths:
        g = next(x for x in ('mi300x', 'mi325x', 'mi350x') if x in p)
        for l in open(p):
            r = json.loads(l)
            if r.get('kind') == 'sens' and not r['warm']:
                d[g, p.split('/sens_')[-1].split('_')[0], r['n']][p.rsplit('_s', 1)[-1][:-6]][r['level']][r['block']] = r
    res = []
    for k in sorted(d):
        good, bad = {}, []
        for s, lv in sorted(d[k].items()):
            if not lv.get('arith') or not lv.get('absent'):
                continue
            m = lambda x: S.median(q['wall_ms'] for q in lv[x].values())
            if m('arith') / m('absent') < GATE:
                good[s] = lv
            else:
                bad.append(s)
        row = dict(gpu=k[0], model=k[1], n=k[2], starts=sorted(good), rejected_pipe=bad, levels={})
        for x in ('absent', 'arith', 'cache', 'mem_low', 'mem_mid', 'mem_high', 'mem_max'):
            rel = lambda b: [S.median(v[x][i]['wall_ms'] / v[b][i]['wall_ms'] for i in v[x] if i in v[b]) for v in good.values() if x in v and set(v[x]) & set(v[b])]
            if good and rel('absent') and rel('arith'):
                row['levels'][x] = dict(ms=S.median(S.median(q['wall_ms'] for q in v[x].values()) for v in good.values() if x in v), vs_absent=S.median(rel('absent')), vs_arith=S.median(rel('arith')),
                                        read_tb_s=S.median(q['read_tb_s'] for v in good.values() for q in v[x].values()), helper_tb_s=S.median(q['helper_tb_s'] for v in good.values() for q in v[x].values()))
        res.append(row)
        print(*k, 'starts', row['starts'], 'rejected', bad, {x: f"{q['ms']:.2f} ({100 * (q['vs_absent'] - 1):+.1f}%) read {q['read_tb_s']:.2f} helper {q['helper_tb_s']:.2f}" for x, q in row['levels'].items()})
    json.dump(res, open(out, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
