"""Rebuild the machine-readable queue (docs/amd/cu_tuning_queue.json) from sacct and the run roots, and print spend. Login-node light."""
import glob
import json
import os
import subprocess

W = os.environ.get('WORK', '/work1/proj_blaisetine/yanggon')
RATE = {'mi3001x': .125, 'mi3501x': .175, 'mi3008x': 1.0, 'mi3258x': 1.2, 'mi3508x': 1.4, 'devel': .1}
rows = subprocess.run(['sacct', '-X', '-P', '-n', '-S', '2027-01-01', '-u', os.environ['USER'], '-o', 'JobID,JobName,Partition,State,ElapsedRaw,NodeList,Start'],
                      capture_output=True, text=True, timeout=50).stdout.split('\n')
jobs, cost = [], 0
for r in rows:
    if r.count('|') != 6 or not r.split('|')[1].startswith('cut-'):
        continue
    j, n, p, s, e, node, t = r.split('|')
    root = (glob.glob(f'{W}/results_amd/*_job{j}') or [None])[0]
    c = int(e) / 3600 * RATE[p]
    cost += c
    d = dict(job=j, name=n[4:], partition=p, state=s.split(' ')[0], hours=round(int(e) / 3600, 3), units=round(c, 3), node=node, start=t, root=root)
    if root:
        d['release'] = open(f'{root}/RELEASE_COMMIT').read().strip()
        d['steps_total'] = sum(1 for l in open(f'{root}/lanes.txt') if l.strip() and l[0] != '#')
        rc = {os.path.basename(f)[5:-3]: int(open(f).read()) for f in glob.glob(f'{root}/done/step_*.rc')}
        d['steps_ok'], d['steps_failed'] = sorted(int(k) for k, v in rc.items() if v == 0), {k: v for k, v in rc.items() if v}
    jobs.append(d)
here = os.path.dirname(os.path.abspath(__file__))
json.dump(dict(units_wallclock_estimate=round(cost, 2), jobs=jobs), open(f'{here}/../../../docs/amd/cu_tuning_queue.json', 'w'), indent=1)
for d in jobs:
    print(d['job'], d['name'], d['state'], d['hours'], 'h', len(d.get('steps_ok', [])), '/', d.get('steps_total'), 'failed', d.get('steps_failed'))
print('units (wallclock x rate)', round(cost, 2))
