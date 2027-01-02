"""Second-session lanes at each boundary. usage: gen_s2.py <analysis.json> <gpu> <v1|v2> <outfile> [cell ...]
For every cell of the GPU with >= 3 starts: tune the untested multiples of 8 between the smallest passing and the next lower
tested count, then three new starts with both counts, the new ones, and the library-only / ablation arms."""
import json
import sys
an, gpu, tag, out, *want = sys.argv[1:]
D = '/work1/proj_blaisetine/yanggon/cut_locks'
L = []
for c in json.load(open(an))['cells']:
    nm = f"{c['model']}_B{c['B']}_L{c['L']}"
    if c['gpu'].split()[-1].lower() != gpu or len(c['starts']) < 3 or (want and nm not in want):
        continue
    q = {int(k[5:]): v['verdict']['5%'] for k, v in c['comparisons'].items() if k.startswith('fair_')}
    P = c['smallest_pass'] or c['full']
    lower = [n for n in q if n < P]
    if not lower:
        continue
    Q = max(lower)
    ex = [n for n in range(Q + 8, P, 8) if n not in q]
    cnt = ','.join(map(str, [n for n in [P] if n != c['full']] + ex[::-1] + [Q]))
    a = f"--model {c['model']} --B {c['B']} --L {c['L']}"
    k2 = f'{D}/{gpu}_{tag}s2_{nm}.json'
    pre = f"{{py}}/tune.py {a} --base-lock {D}/{gpu}_{tag}_{nm}.json --extra {','.join(map(str, ex)) or Q} --lock {k2} --out {{root}}/tune_{nm}.jsonl"
    L.append(' && '.join([pre] + [f'{{py}}/confirm.py {a} --counts {cnt} --arms S,X,T --ablate L,P,A --start {s} --lock {k2} --out {{root}}/confirm_{nm}_s{s}.jsonl' for s in (6, 7, 8)]))
    print(nm, 'pass', P, 'next', Q, 'new', ex)
open(out, 'w').write('\n'.join(L) + '\n')
