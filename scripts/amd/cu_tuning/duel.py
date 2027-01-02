"""Merge two locks from one head-to-head selection run (confirm.py --also, start 90). For every CU count, the full GPU included, the choice
with the lower median step time is kept. usage: duel.py new_lock old_lock selection.jsonl merged_lock"""
import json
import os
import statistics as S
import sys
new, old, sel, out = sys.argv[1:]
if os.path.exists(out):
    sys.exit(f'{out} exists')
N, O, t, done = json.load(open(new)), json.load(open(old)), {}, False
for l in open(sel):
    x = json.loads(l)
    done |= x['kind'] == 'done'
    if x['kind'] == 'trial':
        t.setdefault(x['arm'], []).append(x['wall_ms'])        # already per decode step
if not done:
    sys.exit('selection run is not complete')
for n in N['counts']:
    k = 'F' if int(n) == int(N['full']) else n
    a, b = S.median(t[f'T_{k}']), S.median(t[f'O_{k}']) if f'O_{k}' in t else float('inf')
    if b < a:
        N['counts'][n] = dict(O['counts'][n])
    N['counts'][n]['duel'] = dict(new=a, old=b, kept='old' if b < a else 'new')
    print(f'DUEL {n}: new {a:.4f} old {b:.4f} kept {N["counts"][n]["duel"]["kept"]}')
N['duel'] = dict(new=new, old=old, selection=sel)
json.dump(N, open(out, 'w'), indent=1)
