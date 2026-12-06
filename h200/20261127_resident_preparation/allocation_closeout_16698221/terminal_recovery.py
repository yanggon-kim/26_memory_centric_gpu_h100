"""Finalize interrupted R36 archive metadata after exact terminal accounting."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / '.git').is_dir())
JOB = '16698221'
ROOT = REPO / 'h200/20261206_job16698221_paired_pipeline'
ROOTS = [ROOT, Path(str(ROOT)+'_competition'), Path(str(ROOT)+'_prefill_traffic')]

def load(p): return json.loads(p.read_text())
def write(p, d):
    with p.open('x') as f: json.dump(d, f, indent=2); f.write('\n')
def snapshot():
    return {str(p.relative_to(REPO)): hashlib.sha256(p.read_bytes()).hexdigest()
            for r in ROOTS for p in r.rglob('*') if p.is_file()}

def main():
    env = dict(os.environ, TZ='UTC')
    raw = subprocess.check_output(['timeout','25s','sacct','-n','-P','-j',JOB,
        '-o','JobIDRaw,State,ExitCode,Start,End,ElapsedRaw,NodeList'], text=True, env=env)
    rows = [l.split('|') for l in raw.splitlines() if l.strip()]
    terminal = {'COMPLETED','FAILED','PREEMPTED','CANCELLED','TIMEOUT',
                'OUT_OF_MEMORY','NODE_FAIL','BOOT_FAIL','DEADLINE','REVOKED'}
    assert {r[0] for r in rows} >= {JOB,JOB+'.batch',JOB+'.extern',JOB+'.0'}
    assert all((r[0]==JOB or r[0].startswith(JOB+'.')) and
               r[1].split()[0].rstrip('+') in terminal for r in rows)
    parent = next(r for r in rows if r[0]==JOB)
    assert parent[1]=='PREEMPTED' and parent[5]=='3717'
    assert not any(list(r.rglob('archive_transfer_*.json')) for r in ROOTS)
    publications=[]
    for r in ROOTS:
        for p in r.rglob('results/publications/*.json'):
            d=load(p)
            assert d['cleanup_complete'] and not d['remaining_pids']
            assert d['status']=='completed' and d['returncode']==0
            publications.append({'path':str(p.relative_to(REPO)), 'data':d})
    # Slurm terminal parent AND every step establishes allocation-process teardown.
    # Separately reject any surviving local archive/checkpoint writer.
    local_writers=[]
    for p in Path('/proc').iterdir():
        if not p.name.isdigit(): continue
        try:
            if p.stat().st_uid != os.getuid(): continue
            args=(p/'cmdline').read_bytes().split(b'\0')
            if any(Path(a.decode(errors='replace')).name in
                   ('checkpoint_h200.py','archive_h200_priority.py') for a in args):
                local_writers.append(int(p.name))
        except (OSError,ValueError): pass
    assert not local_writers, local_writers
    before=snapshot(); time.sleep(3); assert snapshot()==before
    outcome=load(ROOT/'results/worker_outcome.json')
    assert outcome['error']=='SystemExit(143)' and outcome['safe_to_archive'] is False
    assert {r['kind']:r['exit_code'] for r in outcome['children']}=={'competition':0,'prefill_traffic':-15}
    assert all(r['passed'] and r['blocked'] is None for r in outcome['thermal_qualification'])
    record=dict(observed_utc=dt.datetime.now(dt.timezone.utc).isoformat(),job_id=JOB,
        status='terminal_quiescence_verified_before_archive',accounting=raw,
        all_parent_and_steps_terminal=True,local_archive_checkpoint_writers=local_writers,
        stable_input_sha256=before,stability_interval_s=3,publications=publications,
        allocation_gpu_hours=2*int(parent[5])/3600,
        original_parent_outcome=outcome,scientific_qualification=False,
        scope='Archive eligibility only. Preserve PREEMPTED state and interrupted prefill; no scientific gate relaxed.')
    write(HERE/'results/terminal_recovery.json',record)
    sys.path.insert(0,str(REPO/'scripts'))
    from h200_priority_campaign import limitation
    for r in (ROOT,ROOTS[2]):
        limitation(r,'R36_preemption',
            'Slurm PREEMPTED after3717s; complete4K3x3x10 retained;32K physical prefill interrupted at4of6 captures; no complete32K contrast',
            'h200/20261127_resident_preparation/allocation_closeout_16698221/results/terminal_recovery.json',
            'Parent signal cleanup retained thermal outcomes and published terminal checkpoint30506a5f; exact terminal steps, publisher cleanup and stable inputs verified before archive',
            'Review complete4K separately; preserve four32K captures and failed third acquisition; finish32K only in an explicitly identified qualified cohort without crossUUID pooling')
    for name in ('results/worker_outcome.json','STATUS.json'):
        p=ROOT/name;d=load(p)
        write(ROOT/'results'/('preemption_original_'+p.name),d)
        d['safe_to_archive']=True
        d['terminal_archive_recovery']=str((HERE/'results/terminal_recovery.json').relative_to(REPO))
        p.write_text(json.dumps(d,indent=2)+'\n')
    (HERE/'analysis/report.md').write_text('# R36 terminal recovery\n\n'
        'Slurm preempted job16698221 after3717seconds (2.065GPU-hours). '
        'The completed4K contention capture remains pending independent review. '
        '32K prefill retained4of6 physical captures and is incomplete. '
        'Exact terminal parent/step states, successful publisher cleanup, both thermal checks '
        'and stable inputs permit archival. Original interruption metadata is preserved; '
        'safe_to_archive changes archive eligibility only. No scientific qualification is inferred.\n')
    print(json.dumps({k:record[k] for k in ('status','allocation_gpu_hours','scientific_qualification')}))

if __name__=='__main__': main()
