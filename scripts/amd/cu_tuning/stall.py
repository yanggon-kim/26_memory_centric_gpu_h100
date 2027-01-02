"""Flag running campaign jobs that stopped writing. usage: stall.py [minutes]   (a hung GPU job looks RUNNING in squeue)"""
import glob
import os
import subprocess
import sys
import time

lim = float(sys.argv[1]) if len(sys.argv) > 1 else 15
W = os.environ.get('WORK', '/work1/proj_blaisetine/yanggon') + '/results_amd'
for l in subprocess.run(['squeue', '-u', os.environ['USER'], '-h', '-t', 'R', '-o', '%i %j'], capture_output=True, text=True).stdout.splitlines():
    j, n = l.split()
    for d in glob.glob(f'{W}/*_job{j}'):
        done = {x[5:-3] for x in os.listdir(f'{d}/done')}
        fs = [f for f in glob.glob(f'{d}/*') if not f.endswith('.telem.jsonl') and os.path.isfile(f)]      # telemetry keeps running after a hang
        age = (time.time() - max(map(os.path.getmtime, fs))) / 60
        bad = [f.split('/')[-1] for f in glob.glob(f'{d}/step_*.log') if f.split('step_')[-1][:-4] not in done and b'Memory Fault' in open(f, 'rb').read()]
        print(f"{'STALLED' if age > lim or bad else 'ok':8}{n} {j} last write {age:.0f} min ago", bad or '')
